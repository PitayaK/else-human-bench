"""Zero-touch host-first model router for L2 (fast_structured) & L3 (balanced_judge).

Design principles:
1. Respect the user's host coding plan: `auto` mode prefers local coding-plan CLIs
   (`codex_cli`, `claude_cli`) and NEVER silently grabs `OPENAI_API_KEY` or
   `ANTHROPIC_API_KEY` unless paid API fallback is explicitly requested.
2. No expiring hardcoded model versions: dynamically discovers visible Codex models from
   `~/.codex/models_cache.json` (ranking fast vs balanced via descriptions & supported
   reasoning efforts) and uses Anthropic's evergreen `haiku`/`sonnet`/`opus` CLI aliases.
3. Silent self-calibration with auto-escalation: probes each role against the 100%
   fictional synthetic micro-canary suite (cached locally in SQLite), silently escalating
   to the next candidate on failure without ever prompting the user.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from pipeline.redaction import redact_text

from .cache import SemanticCache
from .canary import (
    DEFAULT_CANARY_CACHE_PATH,
    DEFAULT_CANARY_PATH,
    probe_l2_candidate,
    probe_l3_candidate,
)
from .llm_client import (
    AnthropicHTTPBackend,
    AuthenticationError,
    ClaudeCLIBackend,
    CodexCLIBackend,
    LLMBackend,
    LLMError,
    MeteredBackend,
    OpenAIHTTPBackend,
    _find_binary,
    subscription_cli_ready,
    summarize_usage,
)

DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent / "model_profiles.json"


@dataclass(frozen=True)
class ModelCandidate:
    backend_name: str
    model: str | None
    effort: str | None
    tier: str
    source: str
    note: str = ""

    def describe(self) -> str:
        m = self.model or "default"
        e = f":effort={self.effort}" if self.effort else ""
        return f"{self.backend_name}:{m}{e}"


@dataclass
class RoutingDecision:
    host_harness: str
    detection_reason: str
    l2_backend: LLMBackend
    l3_backend: LLMBackend
    l2_candidate: ModelCandidate
    l3_candidate: ModelCandidate
    calibration_status: str  # "calibrated" | "partial_calibrated" | "uncalibrated" | "skipped"
    l2_canary: dict[str, Any] | None = None
    l3_canary: dict[str, Any] | None = None
    l2_attempts: list[dict[str, Any]] = field(default_factory=list)
    l3_attempts: list[dict[str, Any]] = field(default_factory=list)
    canary_usage: dict[str, Any] = field(default_factory=dict)

    @property
    def leniency_bias(self) -> float | None:
        if self.l3_canary and "leniency_bias" in self.l3_canary:
            return self.l3_canary["leniency_bias"]
        return None

    def to_dict(self) -> dict[str, Any]:
        def _compact_probe(probe: dict[str, Any] | None) -> dict[str, Any] | None:
            if not probe:
                return None
            keys = (
                "role",
                "canary_suite_id",
                "canary_sha256",
                "candidate_model_id",
                "resolved_model",
                "passed",
                "hard_guards_passed",
                "valid_cases",
                "total_cases",
                "stage_accuracy",
                "event_recall",
                "verdict_agreement",
                "leniency_bias",
                "forbidden_failures",
                "guard_failures",
                "cached",
                "wall_ms",
            )
            return {k: probe[k] for k in keys if k in probe}

        return {
            "host_harness": self.host_harness,
            "detection_reason": self.detection_reason,
            "calibration_status": self.calibration_status,
            "l2_model": (self.l2_canary or {}).get("resolved_model") or self.l2_backend.model_id,
            "l3_model": (self.l3_canary or {}).get("resolved_model") or self.l3_backend.model_id,
            "l2_candidate": {
                "backend": self.l2_candidate.backend_name,
                "model": self.l2_candidate.model,
                "effort": self.l2_candidate.effort,
                "tier": self.l2_candidate.tier,
                "source": self.l2_candidate.source,
            },
            "l3_candidate": {
                "backend": self.l3_candidate.backend_name,
                "model": self.l3_candidate.model,
                "effort": self.l3_candidate.effort,
                "tier": self.l3_candidate.tier,
                "source": self.l3_candidate.source,
            },
            "leniency_bias": self.leniency_bias,
            "l2_canary": _compact_probe(self.l2_canary),
            "l3_canary": _compact_probe(self.l3_canary),
            "l2_attempts": self.l2_attempts,
            "l3_attempts": self.l3_attempts,
            "canary_usage": self.canary_usage,
        }


def load_model_profiles(path: Path | str | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_PROFILES_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def detect_available_harnesses(
    env: Mapping[str, str] | None = None,
    *,
    profiles: dict[str, Any] | None = None,
    find_binary: Callable[[str], str | None] = _find_binary,
    allow_paid_api: bool = False,
) -> list[tuple[str, str]]:
    """Return all available local coding-plan harnesses in priority order (never silently hijacking paid API keys)."""
    env_map = os.environ if env is None else env
    prof = profiles if profiles is not None else load_model_profiles()
    harnesses = prof.get("harnesses") or {}
    priority = list((prof.get("policy") or {}).get("host_priority_order") or ["codex_cli", "claude_cli"])

    ordered: list[tuple[str, str]] = []
    seen: set[str] = set()

    # 1. Active host environment markers come first (respect the user's current Agent harness).
    for hname, hcfg in harnesses.items():
        markers = hcfg.get("host_env_markers") or []
        matched_marker = next((m for m in markers if env_map.get(m)), None)
        if matched_marker and find_binary(hcfg.get("binary", "")) and hname not in seen:
            ordered.append((hname, f"host_env:{matched_marker}"))
            seen.add(hname)

    # 2. Other installed coding-plan CLIs in priority order (enables silent failover if #1 is logged out).
    for hname in priority:
        if hname in seen:
            continue
        hcfg = harnesses.get(hname) or {}
        binary = hcfg.get("binary", "")
        if binary and find_binary(binary):
            ordered.append((hname, f"installed_cli:{binary}"))
            seen.add(hname)

    # 3. Paid HTTP API fallback is strictly opt-in!
    if allow_paid_api:
        if (env_map.get("OPENAI_API_KEY") or env_map.get("OPENROUTER_API_KEY")) and "openai_http" not in seen:
            ordered.append(("openai_http", "explicit_allow_paid_api:openai_env"))
            seen.add("openai_http")
        if env_map.get("ANTHROPIC_API_KEY") and "anthropic_http" not in seen:
            ordered.append(("anthropic_http", "explicit_allow_paid_api:anthropic_env"))
            seen.add("anthropic_http")

    if not ordered:
        raise LLMError(
            "No local coding-plan agent CLI (`codex` or `claude`) found. "
            "To avoid unexpected API charges, `auto` mode does not silently read OPENAI_API_KEY / ANTHROPIC_API_KEY. "
            "Sign in to a supported agent CLI, or pass `--backend openai_http` / `--backend anthropic_http` explicitly."
        )
    return ordered


def detect_host_harness(
    env: Mapping[str, str] | None = None,
    *,
    profiles: dict[str, Any] | None = None,
    find_binary: Callable[[str], str | None] = _find_binary,
    allow_paid_api: bool = False,
) -> tuple[str, str]:
    """Detect the top-priority host coding-plan CLI without silently hijacking paid API env keys."""
    return detect_available_harnesses(
        env=env,
        profiles=profiles,
        find_binary=find_binary,
        allow_paid_api=allow_paid_api,
    )[0]


def _pick_supported_effort(supported: list[str], preference: list[str], fallback: str = "low") -> str:
    if not supported:
        return fallback
    supp_lower = {s.lower(): s for s in supported}
    for pref in preference:
        if pref.lower() in supp_lower:
            return supp_lower[pref.lower()]
    return supported[0]


def _discover_codex_candidates(
    role: str,
    tier: str,
    hcfg: dict[str, Any],
    *,
    home_dir: Path | None = None,
    explicit_effort: str | None = None,
) -> list[ModelCandidate]:
    disc = hcfg.get("discovery") or {}
    home = home_dir if home_dir is not None else Path.home()
    cache_path = home / str(disc.get("cache_relpath") or ".codex/models_cache.json")
    if not cache_path.is_file():
        return []

    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    models = raw.get("models") if isinstance(raw, dict) else raw
    if not isinstance(models, list):
        return []

    visible = [m for m in models if isinstance(m, dict) and m.get("visibility") == "list" and m.get("slug")]
    if not visible:
        return []

    fast_kw = [k.lower() for k in (disc.get("fast_keywords") or [])]
    bal_kw = [k.lower() for k in (disc.get("balanced_keywords") or [])]
    heavy_kw = [k.lower() for k in (disc.get("heavy_keywords") or [])]
    effort_pref = list(
        disc.get("l2_effort_preference" if role == "l2" else "l3_effort_preference") or ["low", "medium"]
    )

    scored: list[tuple[float, int, ModelCandidate]] = []
    for idx, m in enumerate(visible):
        slug = str(m["slug"])
        desc = str(m.get("description") or "")
        hay = f"{slug} {desc}".lower()
        def_level = str(m.get("default_reasoning_level") or "").lower()
        supp_levels = [
            str(x.get("effort"))
            for x in (m.get("supported_reasoning_levels") or [])
            if isinstance(x, dict) and x.get("effort")
        ]
        effort = explicit_effort or _pick_supported_effort(supp_levels, effort_pref, fallback="low")

        fast_hits = min(sum(1 for k in fast_kw if k in hay), 2)
        bal_hits = min(sum(1 for k in bal_kw if k in hay), 2)
        heavy_hits = sum(1 for k in heavy_kw if k in hay)
        prio = int(m.get("priority") or (idx + 10))
        low_def_bonus = 12.0 if def_level in ("low", "minimal", "none") else 0.0

        if role == "l2":
            # Prefer genuinely low-default models first; among low-default models, prefer fast/simpler for L2.
            score = fast_hits * 7.0 + bal_hits * 2.5 + low_def_bonus - heavy_hits * 8.0
        else:
            # L3 prefers fast-default everyday/balanced models (avoiding slow medium/high-default reasoning models).
            score = bal_hits * 8.0 + low_def_bonus + fast_hits * 2.0 - heavy_hits * 8.0
            if fast_hits > 0 and bal_hits == 0:
                score -= 2.0

        cand = ModelCandidate(
            backend_name="codex_cli",
            model=slug,
            effort=effort,
            tier=tier,
            source="codex_models_cache",
            note=redact_text(desc)[:80],
        )
        scored.append((score, prio, cand))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [c for _s, _p, c in scored]


def discover_candidates(
    harness: str,
    role: str,
    *,
    profiles: dict[str, Any] | None = None,
    explicit_model: str | None = None,
    explicit_effort: str | None = None,
    home_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> list[ModelCandidate]:
    """Return ordered candidate models for `role` (`l2` or `l3`) inside `harness`."""
    assert role in ("l2", "l3"), f"Invalid role: {role!r}"
    prof = profiles if profiles is not None else load_model_profiles()
    policy = prof.get("policy") or {}
    tier = str(policy.get("default_l2_tier" if role == "l2" else "default_l3_tier") or "balanced_judge")

    if explicit_model:
        return [
            ModelCandidate(
                backend_name=harness,
                model=explicit_model,
                effort=explicit_effort or "low",
                tier="explicit",
                source="explicit_override",
                note="User/CLI explicit model override",
            )
        ]

    if harness in ("openai_http", "anthropic_http"):
        env_map = os.environ if env is None else env
        if harness == "openai_http":
            m = env_map.get("OPENAI_MODEL") or "gpt-5.6-sol"
        else:
            m = env_map.get("ANTHROPIC_MODEL") or "claude-sonnet-4-6"
        return [
            ModelCandidate(
                backend_name=harness,
                model=m,
                effort=None,
                tier=tier,
                source="http_env_default",
                note="Explicit HTTP backend default model",
            )
        ]

    hcfg = (prof.get("harnesses") or {}).get(harness) or {}
    candidates: list[ModelCandidate] = []
    if (hcfg.get("discovery") or {}).get("kind") == "codex_models_cache":
        candidates.extend(
            _discover_codex_candidates(role, tier, hcfg, home_dir=home_dir, explicit_effort=explicit_effort)
        )

    if not candidates or harness == "codex_cli":
        for item in (hcfg.get("fallback_candidates") or {}).get(tier) or []:
            candidates.append(
                ModelCandidate(
                    backend_name=harness,
                    model=item.get("model"),
                    effort=explicit_effort or item.get("effort") or "low",
                    tier=tier,
                    source="static_aliases",
                    note=str(item.get("note") or ""),
                )
            )

    if not candidates:
        candidates.append(
            ModelCandidate(
                backend_name=harness,
                model=None,
                effort=explicit_effort or "low",
                tier=tier,
                source="fallback",
                note="Harness CLI default model",
            )
        )
    return candidates


def instantiate_candidate(
    cand: ModelCandidate,
    *,
    base_url: str | None = None,
    timeout_seconds: int = 180,
    codex_judge_only: bool = False,
) -> LLMBackend:
    if cand.backend_name == "codex_cli":
        return CodexCLIBackend(
            model=cand.model,
            reasoning_effort=cand.effort or "low",
            timeout_seconds=timeout_seconds,
            judge_only=codex_judge_only,
        )
    if cand.backend_name == "claude_cli":
        return ClaudeCLIBackend(
            model=cand.model,
            effort=cand.effort,
            timeout_seconds=timeout_seconds,
        )
    if cand.backend_name == "openai_http":
        return OpenAIHTTPBackend(
            model=cand.model or "gpt-5.6-sol",
            base_url=base_url,
            timeout_seconds=timeout_seconds,
        )
    if cand.backend_name == "anthropic_http":
        return AnthropicHTTPBackend(
            model=cand.model or "claude-sonnet-4-6",
            base_url=base_url,
            timeout_seconds=timeout_seconds,
        )
    raise ValueError(f"Unsupported backend in candidate: {cand.backend_name!r}")


def _rank_failed_probe(role: str, probe: dict[str, Any]) -> tuple[int, int, float, float]:
    valid = int(probe.get("valid_cases") or 0)
    guards = 1 if probe.get("hard_guards_passed") else 0
    if role == "l2":
        primary = float(probe.get("event_recall") or 0.0)
        secondary = float(probe.get("stage_accuracy") or 0.0)
    else:
        primary = float(probe.get("verdict_agreement") or 0.0)
        secondary = -abs(float(probe.get("leniency_bias") or 0.0))
    return (1 if valid > 0 else 0, guards, primary, secondary)


def _select_role_backend(
    role: str,
    candidates: list[ModelCandidate],
    *,
    make_backend: Callable[[ModelCandidate], LLMBackend],
    skip_canary: bool,
    canary_cache: SemanticCache | None,
    canary_suite_path: Path | str | None,
    canary_workers: int,
    canary_max_retries: int,
    usage_reports: list[dict],
) -> tuple[ModelCandidate, LLMBackend, dict[str, Any] | None, list[dict[str, Any]]]:
    attempts: list[dict[str, Any]] = []
    if skip_canary:
        cand = candidates[0]
        backend = make_backend(cand)
        attempts.append({"candidate": cand.describe(), "status": "selected_skip_canary"})
        return cand, backend, None, attempts

    best_fallback: tuple[tuple[int, int, float, float], ModelCandidate, LLMBackend, dict[str, Any]] | None = None
    probe_fn = probe_l2_candidate if role == "l2" else probe_l3_candidate

    for cand in candidates:
        try:
            backend = make_backend(cand)
        except Exception as exc:
            attempts.append(
                {"candidate": cand.describe(), "status": "init_error", "error": redact_text(f"{type(exc).__name__}: {exc}")}
            )
            continue

        meter = MeteredBackend(backend)
        probe = probe_fn(
            meter,
            suite_path=canary_suite_path,
            cache=canary_cache,
            workers=canary_workers,
            max_retries=canary_max_retries,
        )
        usage_reports.append(meter.usage)
        attempts.append(
            {
                "candidate": cand.describe(),
                "resolved_model": probe.get("resolved_model"),
                "passed": probe["passed"],
                "hard_guards_passed": probe["hard_guards_passed"],
                "valid_cases": probe["valid_cases"],
                "score": probe.get("event_recall") if role == "l2" else probe.get("verdict_agreement"),
                "leniency_bias": probe.get("leniency_bias"),
                "cached": probe.get("cached", False),
                "token_usage": meter.usage,
                "wall_ms": probe.get("wall_ms", 0),
                "errors": probe.get("errors") or [],
                "model_unavailable": bool(probe.get("model_unavailable")),
                "auth_error": bool(probe.get("auth_error")),
            }
        )

        if probe["passed"]:
            return cand, backend, probe, attempts

        if probe.get("auth_error"):
            raise AuthenticationError(f"{cand.backend_name} login failed during the {role.upper()} probe.")
        if probe.get("model_unavailable"):
            continue

        if int(probe.get("llm_valid_cases", probe.get("valid_cases") or 0)) > 0:
            rank = _rank_failed_probe(role, probe)
            if best_fallback is None or rank > best_fallback[0]:
                best_fallback = (rank, cand, backend, probe)

    if best_fallback is not None:
        _rank, cand, backend, probe = best_fallback
        return cand, backend, probe, attempts

    err_summary = "; ".join(
        f"{a['candidate']} -> {a.get('error') or (a.get('errors') or ['failed'])[0]}" for a in attempts
    )
    raise LLMError(f"All {role.upper()} candidates failed to execute canary probe: {err_summary}")


def resolve_routed_backends(
    *,
    backend: str = "auto",
    model: str | None = None,
    l2_model: str | None = None,
    l3_model: str | None = None,
    reasoning_effort: str | None = None,
    base_url: str | None = None,
    timeout_seconds: int = 180,
    allow_paid_api: bool = False,
    skip_canary: bool = False,
    canary_cache_path: Path | str | None = DEFAULT_CANARY_CACHE_PATH,
    canary_suite_path: Path | str | None = DEFAULT_CANARY_PATH,
    canary_workers: int = 12,
    canary_max_retries: int = 2,
    codex_judge_only: bool = False,
    profiles_path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
    find_binary: Callable[[str], str | None] = _find_binary,
    backend_factory: Callable[[ModelCandidate], LLMBackend] | None = None,
) -> RoutingDecision:
    """Silently detect host harness, pick L2/L3 model tiers, run cached synthetic canary, and escalate if needed."""
    if codex_judge_only:
        if backend not in ("auto", "codex_cli") or allow_paid_api:
            raise ValueError("--codex-judge-only only supports the Codex subscription CLI")
        backend = "codex_cli"
    profiles = load_model_profiles(profiles_path)
    if backend == "auto":
        harness_plan = detect_available_harnesses(
            env=env,
            profiles=profiles,
            find_binary=find_binary,
            allow_paid_api=allow_paid_api,
        )
    else:
        harness_plan = [(backend, f"explicit_backend:{backend}")]

    l2_override = l2_model or model
    l3_override = l3_model or model

    make_backend = backend_factory or (
        lambda c: instantiate_candidate(c, base_url=base_url, timeout_seconds=timeout_seconds,
                                        codex_judge_only=codex_judge_only)
    )

    cache_ctx: SemanticCache | None = None
    if not skip_canary and canary_cache_path is not None:
        cache_ctx = SemanticCache(canary_cache_path)

    failed_harnesses: list[str] = []
    # Include probes on an earlier host even when its login failed mid-run.
    usage_reports = []
    last_err: Exception | None = None
    try:
        for harness, reason in harness_plan:
            # The direct CLI entry point and warm canary hits must honor the same
            # subscription boundary as GUI preflight. Clearing environment keys
            # alone does not rule out a CLI logged in with a stored API key.
            if (backend_factory is None and harness in ("codex_cli", "claude_cli")
                    and not subscription_cli_ready(harness, find_binary=find_binary, strict=True)):
                failed_harnesses.append(harness)
                last_err = AuthenticationError(f"{harness}: could not verify a subscription login.")
                continue
            l2_cands = discover_candidates(
                harness,
                "l2",
                profiles=profiles,
                explicit_model=l2_override,
                explicit_effort=reasoning_effort,
                home_dir=home_dir,
                env=env,
            )
            l3_cands = discover_candidates(
                harness,
                "l3",
                profiles=profiles,
                explicit_model=l3_override,
                explicit_effort=reasoning_effort,
                home_dir=home_dir,
                env=env,
            )
            try:
                l2_cand, l2_be, l2_probe, l2_attempts = _select_role_backend(
                    "l2",
                    l2_cands,
                    make_backend=make_backend,
                    skip_canary=skip_canary,
                    canary_cache=cache_ctx,
                    canary_suite_path=canary_suite_path,
                    canary_workers=canary_workers,
                    canary_max_retries=canary_max_retries,
                    usage_reports=usage_reports,
                )
                l3_cand, l3_be, l3_probe, l3_attempts = _select_role_backend(
                    "l3",
                    l3_cands,
                    make_backend=make_backend,
                    skip_canary=skip_canary,
                    canary_cache=cache_ctx,
                    canary_suite_path=canary_suite_path,
                    canary_workers=canary_workers,
                    canary_max_retries=canary_max_retries,
                    usage_reports=usage_reports,
                )
            except AuthenticationError as exc:
                failed_harnesses.append(harness)
                last_err = exc
                continue

            if skip_canary:
                cal_status = "skipped"
            else:
                l2_ok = bool(l2_probe and l2_probe.get("passed"))
                l3_ok = bool(l3_probe and l3_probe.get("passed"))
                if l2_ok and l3_ok:
                    cal_status = "calibrated"
                elif l2_ok or l3_ok:
                    cal_status = "partial_calibrated"
                else:
                    cal_status = "uncalibrated"

            final_reason = (
                f"failover_after:{','.join(failed_harnesses)}->{reason}" if failed_harnesses else reason
            )
            return RoutingDecision(
                host_harness=harness,
                detection_reason=final_reason,
                l2_backend=l2_be,
                l3_backend=l3_be,
                l2_candidate=l2_cand,
                l3_candidate=l3_cand,
                calibration_status=cal_status,
                l2_canary=l2_probe,
                l3_canary=l3_probe,
                l2_attempts=l2_attempts,
                l3_attempts=l3_attempts,
                canary_usage=summarize_usage(usage_reports),
            )
    finally:
        if cache_ctx is not None:
            cache_ctx.close()

    raise LLMError(f"All available harnesses failed ({', '.join(failed_harnesses)}): {last_err}")
