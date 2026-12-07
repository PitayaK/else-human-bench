"""Zero-dependency structured-JSON LLM backends for L2 & L3 semantic evaluation.

Supported real LLM backends:
- `codex_cli`: headless `codex exec --ephemeral --ignore-user-config --ignore-rules` (zero session pollution)
- `claude_cli`: headless `claude -p --no-session-persistence --tools ""` (zero session pollution)
- `openai_http`: any OpenAI-compatible Chat Completions endpoint (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL`)
- `anthropic_http`: Anthropic Messages API (`ANTHROPIC_API_KEY`)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from pipeline.redaction import redact_data, redact_text


def _mask_auth_echo(text: str, known_key: str) -> str:
    """Mask the literal transport key even in JSON strings embedded in provider responses."""
    marker = "[REDACTED:secret]"
    spellings = {known_key}
    if not known_key.isascii() or not known_key.isprintable() or '\\' in known_key or '"' in known_key:
        spellings.update(json.dumps(known_key, ensure_ascii=ascii_only)[1:-1] for ascii_only in (True, False))
    for spelling in sorted(spellings, key=len, reverse=True):
        text = text.replace(spelling, marker)
    return text


def _mask_auth_data(value, known_key):
    if isinstance(value, str):
        return _mask_auth_echo(value, known_key)
    if isinstance(value, list):
        return [_mask_auth_data(item, known_key) for item in value]
    if isinstance(value, dict):
        result = {}
        for name, item in value.items():
            safe_name = _mask_auth_echo(name, known_key)
            if safe_name in result:
                raise LLMError("Ambiguous fields after masking the transport key.")
            result[safe_name] = _mask_auth_data(item, known_key)
        return result
    return value


@dataclass
class LLMCallResult:
    data: dict
    backend: str
    model: str
    latency_ms: int
    attempts: int = 1
    usage: dict = field(default_factory=dict)

    def redacted(self) -> LLMCallResult:
        self.data = redact_data(self.data)
        self.model = redact_text(self.model)
        self.usage = redact_data(self.usage)
        return self


class LLMError(RuntimeError):
    """Raised for a failed model call or invalid response; diagnostics are safe to display."""

    def __init__(self, message: str):
        super().__init__(redact_text(message))


class NonRetryableLLMError(LLMError):
    """Raised on deterministic auth/login/permission errors that should never be retried."""


class ModelUnavailableError(NonRetryableLLMError):
    """The current account cannot select this model; other candidates may work."""


_MODEL_UNAVAILABLE = re.compile(
    r"model_not_found|model_not_in_accessible_catalog|is not supported when using", re.I
)
_NON_RETRYABLE_RE = re.compile(
    r"(not logged in|please run /login|invalid api key|unauthorized|authentication failed|"
    r"account.*not.*authorized)",
    re.I,
)


def _is_non_retryable_error(msg: str) -> bool:
    return bool(_NON_RETRYABLE_RE.search(msg or ""))


def subscription_cli_env() -> dict[str, str]:
    """Leave the CLI's subscription login available without inheriting API billing overrides."""
    excluded = {
        "OPENAI_API_KEY", "CODEX_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN", "OPENAI_BASE_URL", "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY",
    }
    return {key: os.environ[key] for key in os.environ if key not in excluded}


def _find_binary(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    home = Path.home()
    candidates = [
        home / ".local/bin" / name,
        Path("/opt/homebrew/bin") / name,
        Path("/usr/local/bin") / name,
    ]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def _extract_json_object(raw: str) -> dict:
    text = (raw or "").strip()
    if not text:
        raise LLMError("Empty response from LLM backend.")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", text)
    if fenced:
        obj = json.loads(fenced.group(1))
        if isinstance(obj, dict):
            return obj
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        obj = json.loads(text[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise LLMError(f"Could not parse JSON object from LLM response: {redact_text(text)[:240]!r}")


CODEX_INPUT_CHAR_LIMIT = 1_048_576


def codex_request_text(system_prompt: str, user_prompt: str) -> str:
    """Actual text sent to codex exec. Budget this complete envelope in L2."""
    return (
        "<SYSTEM_INSTRUCTIONS>\n" + system_prompt.strip() + "\n</SYSTEM_INSTRUCTIONS>\n\n"
        + "<TASK_INPUT>\n" + user_prompt.strip() + "\n</TASK_INPUT>\n\n"
        + "Return ONLY a single valid JSON object matching the required output schema. Do not invoke any tools."
    )


def _validation_retry_prompt(system_prompt: str, user_prompt: str, errors: list[str]) -> str:
    header = "\n\n[VALIDATION FEEDBACK — FIX ALL ERRORS BELOW AND RE-EMIT VALID JSON]\n"
    feedback = header + "\n".join(f"- {redact_text(error)}" for error in errors)
    room = CODEX_INPUT_CHAR_LIMIT - len(codex_request_text(system_prompt, user_prompt))
    if len(feedback) > room:
        # Only shorten program-generated feedback, never the original model input.
        feedback = header + f"Validation failed ({len(errors)} errors). Recheck all IDs and coverage."
        if len(feedback) > room:
            return user_prompt
    return user_prompt.rstrip() + feedback


class LLMBackend:
    """Base protocol for structured JSON LLM judging."""

    backend_name: str = "base"

    @property
    def model_id(self) -> str:
        raise NotImplementedError

    def _call_once(self, *, system_prompt: str, user_prompt: str, schema: dict, schema_name: str) -> LLMCallResult:
        raise NotImplementedError

    def _diagnostic(self, detail):
        key = getattr(self, "api_key", None)
        return redact_text(_mask_auth_echo(detail, key) if key else detail)

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: dict,
        schema_name: str,
        validator: Callable[[dict], list[str]] | None = None,
        max_retries: int = 3,
    ) -> LLMCallResult:
        # Coordinators, instrumentation and custom backends also receive the safe working copy.
        # Concrete transports repeat the gate at dispatch for direct calls and retry feedback.
        system_prompt = redact_text(system_prompt)
        user_prompt = redact_text(user_prompt)
        schema = redact_data(schema)
        schema_name = redact_text(schema_name)
        prompt = user_prompt
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                result = self._call_once(
                    system_prompt=system_prompt,
                    user_prompt=prompt,
                    schema=schema,
                    schema_name=schema_name,
                )
                result.redacted()
                result.attempts = attempt
                if validator is not None:
                    errors = validator(result.data)
                    if errors:
                        errors = [self._diagnostic(error) for error in errors]
                        last_error = LLMError("Schema/structural validation failed: " + "; ".join(errors))
                        if attempt < max_retries:
                            prompt = _validation_retry_prompt(system_prompt, user_prompt, errors)
                            continue
                        raise last_error
                return result
            except NonRetryableLLMError as exc:
                raise type(exc)(self._diagnostic(str(exc))) from None
            except Exception as exc:
                detail = self._diagnostic(str(exc))
                if _MODEL_UNAVAILABLE.search(detail):
                    raise ModelUnavailableError(f"{self.backend_name} model unavailable: {detail}") from None
                if _is_non_retryable_error(detail):
                    raise NonRetryableLLMError(f"{self.backend_name} auth/config error: {detail}") from None
                last_error = LLMError(detail)
                if attempt < max_retries:
                    time.sleep(min(2.0 * attempt, 6.0))
                    continue
                raise LLMError(f"{self.backend_name} failed after {attempt} attempts: {detail}") from None
        raise LLMError(f"{self.backend_name} failed: {last_error}")


_CODEX_BLOAT_FEATURES = (
    "apps",
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "computer_use",
    "image_generation",
    "in_app_browser",
    "goals",
    "code_mode_host",
    "hooks",
)
_CODEX_DISABLED_CACHE: dict[str, tuple[str, ...]] = {}


def _detect_codex_disable_flags(binary: str) -> tuple[str, ...]:
    """Query `codex features list` once per binary to safely disable heavy unused agent tools."""
    if binary in _CODEX_DISABLED_CACHE:
        return _CODEX_DISABLED_CACHE[binary]
    flags: list[str] = []
    try:
        proc = subprocess.run(
            [binary, "features", "list"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            enabled: set[str] = set()
            for line in (proc.stdout or "").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[-1].lower() == "true":
                    enabled.add(parts[0])
            for feat in _CODEX_BLOAT_FEATURES:
                if feat in enabled:
                    flags.extend(["--disable", feat])
    except Exception:
        flags = []
    result = tuple(flags)
    _CODEX_DISABLED_CACHE[binary] = result
    return result


class _ModelTransport(LLMBackend):
    """Final boundary shared by real CLI/HTTP transports, including direct dispatch and retries."""

    def _call_once(self, *, system_prompt: str, user_prompt: str, schema: dict, schema_name: str) -> LLMCallResult:
        if redact_text(self.model_id) != self.model_id:
            raise NonRetryableLLMError("Model identifier contains credential-like text.")
        try:
            auth_key = getattr(self, "api_key", None)
            if auth_key:
                system_prompt = _mask_auth_echo(system_prompt, auth_key)
                user_prompt = _mask_auth_echo(user_prompt, auth_key)
                schema = _mask_auth_data(schema, auth_key)
            result = self._dispatch(system_prompt=redact_text(system_prompt), user_prompt=redact_text(user_prompt),
                                    schema=redact_data(schema), schema_name=redact_text(schema_name))
            if auth_key:
                result.data = _mask_auth_data(result.data, auth_key)
                result.model = _mask_auth_echo(result.model, auth_key)
                result.usage = _mask_auth_data(result.usage, auth_key)
            return result.redacted()
        except Exception as exc:
            # Never chain an upstream exception containing unredacted stderr, URLs or response bodies.
            detail = self._diagnostic(str(exc))
            if detail != str(exc):
                safe_type = type(exc) if isinstance(exc, LLMError) else LLMError
                raise safe_type(detail) from None
            raise

    def _dispatch(self, *, system_prompt: str, user_prompt: str, schema: dict, schema_name: str) -> LLMCallResult:
        raise NotImplementedError


class CodexCLIBackend(_ModelTransport):
    """Headless ephemeral `codex exec` backend (strict JSON schema, zero session persistence, streaming early return)."""

    backend_name = "codex_cli"

    def __init__(
        self,
        *,
        model: str | None = None,
        reasoning_effort: str = "low",
        timeout_seconds: int = 180,
        binary: str | None = None,
    ):
        self.binary = binary or _find_binary("codex")
        if not self.binary:
            raise LLMError("`codex` CLI not found on PATH or standard install directories.")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout_seconds = timeout_seconds

    @property
    def model_id(self) -> str:
        base = self.model or "codex-default"
        return f"codex_cli:{base}:effort={self.reasoning_effort}"

    def build_command(self, *, workdir: Path, schema_path: Path, out_path: Path | None = None) -> list[str]:
        # Accept legacy out_path callers, but carry raw responses only over the stdout pipe.
        cmd = [
            self.binary,
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "-s",
            "read-only",
            "--skip-git-repo-check",
            "-C",
            str(workdir),
            "--output-schema",
            str(schema_path),
            "--json",
        ]
        cmd.extend(_detect_codex_disable_flags(self.binary))
        if self.model:
            cmd.extend(["-m", self.model])
        if self.reasoning_effort:
            cmd.extend(["-c", f"model_reasoning_effort={self.reasoning_effort}"])
        cmd.append("-")
        return cmd

    def _dispatch(self, *, system_prompt: str, user_prompt: str, schema: dict, schema_name: str) -> LLMCallResult:
        t0 = time.monotonic()
        combined_prompt = codex_request_text(system_prompt, user_prompt)
        with tempfile.TemporaryDirectory(prefix="ehb-codex-judge-") as tmp:
            root = Path(tmp)
            schema_path = root / "response.schema.json"
            schema_path.write_text(json.dumps(schema, ensure_ascii=False), encoding="utf-8")
            cmd = self.build_command(workdir=root, schema_path=schema_path)
            proc = subprocess.Popen(
                cmd,
                env=subscription_cli_env(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
            try:
                proc.stdin.write(combined_prompt)
                proc.stdin.close()
            except BrokenPipeError:
                pass

            streamed_text: str | None = None
            usage: dict = {}
            turn_done = False
            deadline = t0 + self.timeout_seconds

            try:
                import selectors

                sel = selectors.DefaultSelector()
                sel.register(proc.stdout, selectors.EVENT_READ)
                try:
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            proc.kill()
                            raise LLMError(f"codex exec timed out after {self.timeout_seconds}s")
                        events = sel.select(timeout=min(remaining, 0.5))
                        if not events:
                            if proc.poll() is not None:
                                break
                            continue
                        line = proc.stdout.readline()
                        if not line:
                            break
                        s = line.strip()
                        if not s.startswith("{"):
                            continue
                        try:
                            ev = json.loads(s)
                        except ValueError:
                            continue
                        etype = ev.get("type")
                        if etype == "item.completed":
                            item = ev.get("item") or {}
                            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                                streamed_text = item["text"]
                        elif etype == "turn.completed":
                            if isinstance(ev.get("usage"), dict):
                                u = ev["usage"]
                                total_t = int(u.get("input_tokens") or 0) + int(u.get("output_tokens") or 0)
                                usage = {**u, "total_tokens": total_t}
                            turn_done = True
                            break
                        elif etype == "turn.failed":
                            msg = redact_text(str(ev.get("error") or ev.get("message") or s))[:300]
                            raise LLMError(f"codex exec error: {msg}")
                        elif etype == "error":
                            msg = str(ev.get("message") or ev.get("error") or s)
                            # Ignore transient Codex reconnect progress events; only abort on fatal errors.
                            if not msg.startswith("Reconnecting") and _MODEL_UNAVAILABLE.search(msg):
                                raise ModelUnavailableError(f"codex exec unavailable model: {redact_text(msg)[:300]}")
                finally:
                    sel.close()

                if turn_done:
                    # Reap child immediately instead of waiting ~3s for Codex CLI shutdown tail.
                    try:
                        proc.wait(timeout=0.15)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=1.5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=1.0)
                    stderr = ""
                else:
                    stderr = proc.stderr.read() or ""
                    proc.wait(timeout=5)
            except Exception:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=2)
                raise
            finally:
                proc.stdout.close()
                proc.stderr.close()
                if not proc.stdin.closed:
                    try:
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass

            resolved_model = self.model or "codex-default"
            if stderr and (match := re.search(r"(?m)^model:\s*(\S+)", stderr)):
                resolved_model = match.group(1)

            raw_out = streamed_text
            if not raw_out:
                err_tail = "\n".join(redact_text(stderr or "").splitlines()[-12:])
                raise LLMError(f"codex exec exited with {proc.returncode}: {err_tail}")
            data = _extract_json_object(raw_out)
        return LLMCallResult(
            data=data,
            backend=self.backend_name,
            model=f"{resolved_model}:effort={self.reasoning_effort}",
            latency_ms=int((time.monotonic() - t0) * 1000),
            usage=usage,
        )


class ClaudeCLIBackend(_ModelTransport):
    """Headless non-persistent `claude -p` backend (tools disabled, strict JSON schema)."""

    backend_name = "claude_cli"

    def __init__(
        self,
        *,
        model: str | None = None,
        effort: str | None = None,
        timeout_seconds: int = 180,
        binary: str | None = None,
    ):
        self.binary = binary or _find_binary("claude")
        if not self.binary:
            raise LLMError("`claude` CLI not found on PATH or standard install directories.")
        self.model = model
        self.effort = effort
        self.timeout_seconds = timeout_seconds

    @property
    def model_id(self) -> str:
        base = self.model or "claude-default"
        suffix = f":effort={self.effort}" if self.effort else ""
        return f"claude_cli:{base}{suffix}"

    def build_command(self, *, system_prompt: str, schema: dict) -> list[str]:
        cmd = [
            self.binary,
            "-p",
            "--no-session-persistence",
            "--tools",
            "",
            "--disable-slash-commands",
            "--output-format",
            "json",
            "--json-schema",
            json.dumps(schema, ensure_ascii=False, separators=(",", ":")),
            "--system-prompt",
            system_prompt,
        ]
        if self.model:
            cmd.extend(["--model", self.model])
        if self.effort:
            cmd.extend(["--effort", self.effort])
        return cmd

    def _dispatch(self, *, system_prompt: str, user_prompt: str, schema: dict, schema_name: str) -> LLMCallResult:
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="ehb-claude-judge-") as tmp:
            cmd = self.build_command(system_prompt=system_prompt, schema=schema)
            proc = subprocess.run(
                cmd,
                env=subscription_cli_env(),
                input=user_prompt,
                text=True,
                capture_output=True,
                cwd=tmp,
                timeout=self.timeout_seconds,
                check=False,
            )
            if proc.returncode != 0:
                detail = redact_text((proc.stdout or proc.stderr or "").strip())[:300]
                raise LLMError(f"claude -p exited with {proc.returncode}: {detail}")
            envelope = _extract_json_object(proc.stdout)
            if envelope.get("is_error"):
                raise LLMError(f"claude -p reported error: {envelope.get('result')}")
            structured = envelope.get("structured_output")
            if isinstance(structured, dict):
                data = structured
            else:
                data = _extract_json_object(str(envelope.get("result") or ""))
            usage = envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {}
        return LLMCallResult(
            data=data,
            backend=self.backend_name,
            model=self.model or "claude-default",
            latency_ms=int((time.monotonic() - t0) * 1000),
            usage=usage,
        )


class OpenAIHTTPBackend(_ModelTransport):
    """OpenAI-compatible HTTP Chat Completions backend with strict JSON schema."""

    backend_name = "openai_http"

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: int = 180,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise LLMError("OPENAI_API_KEY (or OPENROUTER_API_KEY) is required for openai_http backend.")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.timeout_seconds = timeout_seconds

    @property
    def model_id(self) -> str:
        return f"openai_http:{self.model}"

    def _dispatch(self, *, system_prompt: str, user_prompt: str, schema: dict, schema_name: str) -> LLMCallResult:
        t0 = time.monotonic()
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            with exc:
                detail = _mask_auth_echo(exc.read().decode("utf-8", errors="replace"), self.api_key)
            err_body = redact_text(detail)[:300]
            raise LLMError(f"OpenAI HTTP {exc.code}: {err_body}") from None
        content = payload["choices"][0]["message"]["content"]
        # The parser may quote an excerpt of malformed content in its diagnostic.
        data = _extract_json_object(_mask_auth_echo(content, self.api_key))
        return LLMCallResult(
            data=data,
            backend=self.backend_name,
            model=payload.get("model") or self.model,
            latency_ms=int((time.monotonic() - t0) * 1000),
            usage=payload.get("usage") or {},
        )


class AnthropicHTTPBackend(_ModelTransport):
    """Anthropic Messages API backend using forced tool_choice for strict JSON schema."""

    backend_name = "anthropic_http"

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: int = 180,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise LLMError("ANTHROPIC_API_KEY is required for anthropic_http backend.")
        self.base_url = (base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com").rstrip("/")
        self.timeout_seconds = timeout_seconds

    @property
    def model_id(self) -> str:
        return f"anthropic_http:{self.model}"

    def _dispatch(self, *, system_prompt: str, user_prompt: str, schema: dict, schema_name: str) -> LLMCallResult:
        t0 = time.monotonic()
        body = {
            "model": self.model,
            "max_tokens": 4096,
            "temperature": 0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "tools": [
                {
                    "name": schema_name,
                    "description": "Emit the structured semantic evaluation result.",
                    "input_schema": schema,
                }
            ],
            "tool_choice": {"type": "tool", "name": schema_name},
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/messages",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            with exc:
                detail = _mask_auth_echo(exc.read().decode("utf-8", errors="replace"), self.api_key)
            err_body = redact_text(detail)[:300]
            raise LLMError(f"Anthropic HTTP {exc.code}: {err_body}") from None
        tool_input = None
        for block in payload.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("name") == schema_name:
                tool_input = block.get("input")
                break
        if not isinstance(tool_input, dict):
            raise LLMError("Anthropic response did not return structured tool_use output.")
        return LLMCallResult(
            data=tool_input,
            backend=self.backend_name,
            model=payload.get("model") or self.model,
            latency_ms=int((time.monotonic() - t0) * 1000),
            usage=payload.get("usage") or {},
        )


def create_backend(
    backend: str = "auto",
    *,
    model: str | None = None,
    reasoning_effort: str = "low",
    base_url: str | None = None,
    timeout_seconds: int = 180,
    allow_paid_api: bool = False,
) -> LLMBackend:
    """Instantiate an explicit or auto-detected real LLM backend.

    When `backend == "auto"`, local coding-plan agent CLIs (`codex`, `claude`) are
    strictly preferred (respecting active host env markers first). Paid HTTP API keys
    (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) are never read automatically unless
    `allow_paid_api=True` or an explicit `openai_http`/`anthropic_http` backend is passed.
    """
    if backend == "codex_cli":
        return CodexCLIBackend(model=model, reasoning_effort=reasoning_effort, timeout_seconds=timeout_seconds)
    if backend == "claude_cli":
        return ClaudeCLIBackend(model=model, effort=reasoning_effort, timeout_seconds=timeout_seconds)
    if backend == "openai_http":
        return OpenAIHTTPBackend(
            model=model or os.environ.get("OPENAI_MODEL", "gpt-5.6-sol"),
            base_url=base_url,
            timeout_seconds=timeout_seconds,
        )
    if backend == "anthropic_http":
        return AnthropicHTTPBackend(
            model=model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
            base_url=base_url,
            timeout_seconds=timeout_seconds,
        )
    if backend != "auto":
        raise ValueError(f"Unsupported backend: {backend!r}")

    # Prefer active host coding-plan CLI first.
    if (os.environ.get("CLAUDECODE") or os.environ.get("CLAUDE_CODE_ENTRYPOINT")) and _find_binary("claude"):
        return ClaudeCLIBackend(model=model, effort=reasoning_effort, timeout_seconds=timeout_seconds)
    if (os.environ.get("CODEX_THREAD_ID") or os.environ.get("CODEX_CI") or os.environ.get("CODEX_SANDBOX")) and _find_binary("codex"):
        return CodexCLIBackend(model=model, reasoning_effort=reasoning_effort, timeout_seconds=timeout_seconds)
    if _find_binary("codex"):
        return CodexCLIBackend(model=model, reasoning_effort=reasoning_effort, timeout_seconds=timeout_seconds)
    if _find_binary("claude"):
        return ClaudeCLIBackend(model=model, effort=reasoning_effort, timeout_seconds=timeout_seconds)
    if allow_paid_api:
        if os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY"):
            return OpenAIHTTPBackend(
                model=model or os.environ.get("OPENAI_MODEL", "gpt-5.6-sol"),
                base_url=base_url,
                timeout_seconds=timeout_seconds,
            )
        if os.environ.get("ANTHROPIC_API_KEY"):
            return AnthropicHTTPBackend(
                model=model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
                base_url=base_url,
                timeout_seconds=timeout_seconds,
            )
    raise LLMError(
        "No local coding-plan agent CLI (`codex` or `claude`) found. "
        "To avoid unexpected API charges, `auto` mode does not silently read OPENAI_API_KEY / ANTHROPIC_API_KEY. "
        "Sign in to `codex` / `claude` CLI, or pass `--backend openai_http` / `--backend anthropic_http` explicitly."
    )
