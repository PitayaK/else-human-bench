"""Build compact, causally faithful L2/L3 context views from L1 snapshots or calibration samples."""
from __future__ import annotations

import hashlib
import json
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, NamedTuple

from parsers.common import _EXIT, _tokens
from pipeline.redaction import redact_data, redact_text
from pipeline.redacted_identity import redact_record
from pipeline.context import branch_context
from pipeline.evidence_store import FILENAME as EVIDENCE_STORE_FILENAME, open_store, read_field
from .repeated_inputs import PriorInputMatch, index_repeated_inputs

AUTO_RULE_FILES = {"claude.md", "agents.md", "gemini.md", "cursorrules", ".cursorrules"}
# Only recognize a literal test *invocation*. Searching arbitrary tool summaries for a
# runner's name confuses a successful file read or executable lookup with a test.
SHELL_TOOLS = {"execcommand", "bash", "shell", "runshellcommand", "commandexecution", "terminal", "command"}
TEST_RUNNERS = {"pytest", "py.test", "jest", "vitest", "mocha", "ctest"}
NON_EXECUTING_OPTIONS = {"-h", "--help", "--version", "--collect-only", "--co", "--listTests",
                         "--list", "--list-tests", "--showConfig", "--dry-run", "--no-run",
                         "--fixtures", "--fixtures-per-test", "--show-only", "-N", "--collectonly",
                         "--markers", "--setup-plan", "--help-config", "--list-reporters", "-list"}
MACHINE_BLOCK_MIN = 32_768
FENCED_BLOCK = re.compile(r"(?ms)^(`{3,})[^\r\n]*\r?\n(.*?)^\1[ \t]*(?=\r?$)")
WEB_BLIND_SPOT_CLIENTS = {"chatgpt", "claude_chat", "doubao_web", "perplexity_web", "gemini_desktop", "gemini_export"}


class PriorEvidence(NamedTuple):
    event_id: str
    source_index: int | None
    inherited_human: str
    execution: str


@dataclass
class TurnView:
    turn_index: int
    event_id: str
    timestamp: str | None
    user_text: str
    user_text_status: str
    evidence_status: str  # "scorable" | "unscorable_evidence_gap"
    answer_parts: list[dict] = field(default_factory=list)
    attached_files: list[str] = field(default_factory=list)
    image_count: int = 0
    assistant_text: str = ""
    context_before_messages: list[dict] = field(default_factory=list)
    steps_summary: list[dict] = field(default_factory=list)
    step_stats: dict = field(default_factory=dict)
    human_gates: list[dict] = field(default_factory=list)
    possible_text_sources: list[dict] = field(default_factory=list)
    delegated_predecessor: dict | None = None
    user_skill_invocations: list[str] = field(default_factory=list)
    native_turn_id: str | None = None
    context_status: str | None = None
    # Read-only evidence available by this submission, in canonical branch order.
    # The integer is an owned turn index or None for non-counting inherited history.
    prior_evidence: tuple[PriorEvidence, ...] = ()
    as_of_submission: bool = False
    prior_input_match: str | None = None


@dataclass
class SessionView:
    client: str
    session_id: str
    turns: list[TurnView]
    workspace: str | None = None
    started_at: str | None = None
    title: str | None = None
    source_blind_spots: list[str] = field(default_factory=list)
    d5_context: dict = field(default_factory=dict)
    is_calibration: bool = False
    calibration_meta: dict = field(default_factory=dict)
    verified_snapshot_sha256: str | None = None
    # Only native root turns of a conversation with verified Claude Project association.
    project_openings: set[int] = field(default_factory=set)
    unverified_attachment_openings: set[int] = field(default_factory=set)

    @property
    def session_key(self) -> list[str]:
        return [self.client, self.session_id]

    @property
    def target_key(self) -> str:
        return f"{self.client}:{self.session_id}"

    def turn_by_index(self, idx: int) -> TurnView | None:
        for t in self.turns:
            if t.turn_index == idx:
                return t
        return None


def _clip(text: str | None, limit: int) -> str:
    s = redact_text(text or "").strip()
    if len(s) <= limit:
        return s
    half = max(60, limit // 2 - 20)
    return s[:half].rstrip() + f"\n... [truncated {len(s) - limit} chars] ...\n" + s[-half:].lstrip()


def _node_runs_tests(args: list[str]) -> bool:
    # Node stops processing runtime options at its first entry script. Values
    # for loader/preload flags belong to the option, not to the user's script.
    takes_value = {"-r", "--require", "--import", "--loader", "--experimental-loader", "-C",
                   "--conditions", "--env-file", "--env-file-if-exists", "--test-reporter",
                   "--test-reporter-destination", "--test-name-pattern", "--test-skip-pattern",
                   "--test-concurrency", "--test-timeout"}
    enabled = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--" or not arg.startswith("-"):
            break
        if ((arg.startswith(("-e", "-p")) and not arg.startswith("--"))
                or arg.split("=", 1)[0] in {"--eval", "--print", "--check", "-c"}):
            return False
        if arg == "--test":
            enabled = True
        i += 2 if arg in takes_value else 1
    return enabled


def _is_test_argv(args: list[str]) -> bool:
    if args and args[0].rsplit("/", 1)[-1] == "env":
        args = args[1:]
    while args and re.fullmatch(r"[A-Za-z_]\w*=.*", args[0]):
        args = args[1:]
    if not args or any(x in NON_EXECUTING_OPTIONS for x in args):
        return False
    exe, args = args[0].rsplit("/", 1)[-1], args[1:]
    if exe in {"npx", "bunx"} and args:
        exe = args.pop(0).rsplit("/", 1)[-1]
    if exe == "node":
        return _node_runs_tests(args)
    if exe in TEST_RUNNERS:
        return not (exe == "vitest" and args[:1] in (["list"], ["init"]))
    if re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", exe):
        while args and args[0] in {"-B", "-I", "-E", "-s", "-S", "-u", "-q", "-O", "-OO"}:
            args.pop(0)
        return args[:2] in (["-m", "pytest"], ["-m", "unittest"])
    if exe in {"go", "cargo", "playwright", "dotnet", "bun"}:
        return args[:1] == ["test"]
    if exe == "cypress":
        return args[:1] == ["run"]
    if exe in {"npm", "pnpm", "yarn"}:
        script = args[1:2] if args[:1] == ["run"] else args[:1]
        return bool(script and (script[0] == "test" or script[0].startswith("test:")))
    return False


def _test_invocation(tool: str, command: str, outcome: str) -> bool:
    if tool.rsplit(".", 1)[-1].replace("_", "").lower() not in SHELL_TOOLS:
        return False
    segments: list[list[str]] = [[]]
    for kind, value in _tokens(command.strip()):
        if kind == "word":
            segments[-1].append(value)
        elif value == "&&" and segments[-1]:
            segments.append([])
        else:
            return False
    if len(segments) > 1 and outcome != "success":
        return False  # Initial cd/build might have failed before tests started.
    return all(segments) and any(_is_test_argv(args) for args in segments)


def _line_selector(words: list[str]) -> bool:
    if not words:
        return False
    name, args = words[0].rsplit("/", 1)[-1], words[1:]
    if name in {"tail", "head"}:
        return (not args or (len(args) == 1 and re.fullmatch(r"-[0-9]+", args[0]) is not None)
                or (len(args) == 2 and args[0] == "-n" and args[1].isdigit()))
    if name != "grep":
        return False
    # Only a single literal pattern, with no file operand, rewrite, or output of its own.
    while args and re.fullmatch(r"-[EFivh]+", args[0]):
        args = args[1:]
    if args[:1] in (["--"], ["-e"]):
        args = args[1:]
    return len(args) == 1 and bool(args[0]) and not args[0].startswith("-")


def _node_test_pipeline(tool: str, command: str) -> bool:
    if tool.rsplit(".", 1)[-1].replace("_", "").lower() not in SHELL_TOOLS or "|" not in command:
        return False
    if "`" in command or "$(" in command:
        return False
    tokens = _tokens(command)
    stages: list[list[tuple[str, str]]] = [[]]
    for kind, value in tokens:
        if (kind, value) == ("op", "|"):
            stages.append([])
        else:
            stages[-1].append((kind, value))
    if len(stages) < 2:
        return False
    runner = stages[0]
    # _tokens ignores integer file descriptors, so confirm a literal stderr merge too.
    if runner[-2:] == [("op", ">&"), ("word", "1")]:
        if not re.search(r"(?<!\S)2>&1\s*\|", command):
            return False
        runner = runner[:-2]
    if (len(runner) >= 3 and runner[0] == ("word", "cd") and runner[1][0] == "word"
            and runner[2] == ("op", "&&")):
        runner = runner[3:]
    if not runner or any(kind != "word" for kind, _ in runner):
        return False
    argv = [v for _, v in runner]
    if argv[0].rsplit("/", 1)[-1] != "node" or not _is_test_argv(argv):
        return False
    for i, arg in enumerate(argv):
        if arg == "--test-reporter" and argv[i+1:i+2] not in (["tap"], ["spec"]):
            return False
        if arg.startswith("--test-reporter=") and arg.split("=", 1)[1] not in {"tap", "spec"}:
            return False
    return all(all(kind == "word" for kind, _ in stage) and _line_selector([v for _, v in stage])
               for stage in stages[1:])


def _receipt_text(result) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return str(result.get("output") or result.get("stdout") or "")
    if isinstance(result, list):
        return "\n".join(str(v.get("text", "")) for v in result if isinstance(v, dict))
    return ""


def _node_summary_verdict(result) -> str | None:
    """Trust one consistent top-level TAP/spec summary, never a filter's exit code."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", _receipt_text(result))
    values = {}
    prefixes = set()
    for prefix, key, value in re.findall(
        r"(?m)^(#|ℹ)[ \t]+(tests|pass|fail|cancelled|skipped|todo)[ \t]+([0-9]{1,12})[ \t\r]*$", text
    ):
        if key in values:
            return None   # Ambiguous suite or duplicate summary.
        prefixes.add(prefix)
        values[key] = int(value)
    if len(prefixes) != 1 or not {"pass", "fail"} <= values.keys():
        return None
    total = values.get("tests")
    known = sum(values.get(key, 0) for key in ("pass", "fail", "cancelled", "skipped", "todo"))
    if total is not None and known != total:
        return None
    if values["fail"] > 0:
        return "failed"
    return "passed" if values["pass"] > 0 and not values.get("cancelled") else None


def _fold_confirmed_receipts(text: str, receipt_hashes: set[str]) -> str:
    """Fold only exact copies of large machine receipts; ambiguous prose stays intact."""
    if len(text) < MACHINE_BLOCK_MIN or not receipt_hashes:
        return text

    def marker(body: str) -> str | None:
        for value in (body, body.removesuffix("\n").removesuffix("\r")):
            if len(value) < MACHINE_BLOCK_MIN:
                continue
            digest = hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()
            if digest in receipt_hashes:
                return f"[已折叠原样粘贴的工具回执：{len(value)} 字符，SHA-256 {digest}]"
        return None

    if replacement := marker(text):
        return replacement
    text = FENCED_BLOCK.sub(lambda match: marker(match.group(2)) or match.group(), text)
    # Also handle verbatim un-fenced pastes separated from instructions by a
    # blank line. Each retained delimiter and unmatched paragraph stays intact.
    return "".join(marker(part) or part for part in re.split(r"(\r?\n[ \t]*\r?\n)", text))


def _is_auto_rule_path(path: str) -> bool:
    name = path.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return name in AUTO_RULE_FILES


def _is_metadata_only_turn(row: dict) -> bool:
    status = str(row.get("user_text_status") or "")
    has_text = bool((row.get("user_text") or "").strip())
    has_files = bool(row.get("attached_files"))
    has_parts = bool(row.get("answer_parts"))
    has_images = bool(row.get("image_count"))
    if status == "metadata_only" and not (has_text or has_files or has_parts or has_images):
        return True
    if row.get("text_observed") is False and not (has_text or has_files or has_parts or has_images):
        return True
    return False


def _error_diagnostic(step: dict) -> str:
    """Extract a small native diagnostic only after the temporal projection."""
    result = step.get("result")
    fields = result if isinstance(result, dict) else {}
    code = fields.get("exit_code", fields.get("exitCode", step.get("exit_code")))
    if code is None:
        match = _EXIT.search(_receipt_text(result)[:2000])
        if match:
            code = int(match[1])
    detail = step.get("error_message") or step.get("error") or fields.get("error") or fields.get("stderr")
    if not detail:
        detail = fields.get("message") or fields.get("output") or (result if isinstance(result, str) else "")
    if not detail and isinstance(result, list):
        detail = "\n".join(str(v.get("text", "")) for v in result if isinstance(v, dict))
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("code") or ""
    bits = [f"exit_code={code}"] if isinstance(code, int) else []
    if isinstance(detail, str) and detail.strip():
        bits.append(_clip(detail, 400))
    return " ".join(bits)


class SnapshotEvidence:
    """Read only requested, causally eligible fields. Cache compact interpretations, never full stdout."""
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.available = (self.directory / EVIDENCE_STORE_FILENAME).is_file()
        self.fields: dict[tuple[str, str, int], str] = {}

    def compact_field(self, step: dict, field: str) -> str:
        if not self.available:
            return ""
        source = "result" if field == "node_summary" else field
        ref = step[source + "_ref"]
        identity = (ref["sha256"], ref["bytes"])
        key = (field, *identity)
        if key not in self.fields:
            with open_store(self.directory) as db:
                value = redact_data(read_field(step, source, db))
            if source == "result":
                self.fields[("result", *identity)] = _error_diagnostic({"result": value})
                self.fields[("node_summary", *identity)] = _node_summary_verdict(value) or ""
                return self.fields[key]
            else:
                if isinstance(value, str):
                    try:
                        value = json.loads(value)
                    except ValueError:
                        value = {}
                command = (value.get("cmd") or value.get("command")) if isinstance(value, dict) else None
                text = shlex.join(command) if isinstance(command, list) and all(isinstance(x, str) for x in command) else command
                text = text if isinstance(text, str) else ""
            self.fields[key] = text
        return self.fields[key]


def _summarize_steps(steps: list[dict], *, max_highlight: int = 12, evidence: SnapshotEvidence | None = None) -> tuple[list[dict], dict]:
    stats = dict.fromkeys(("success", "error", "unknown", "writes", "tests_passed", "tests_failed",
                           "ui_confirmed", "backend_returned_only", "pending_at_turn_time"), 0)
    stats.update(total=len(steps), auto_rule_reads_excluded=[])
    important, routine = [], []
    for idx, step in enumerate(steps, 1):
        tool = str(step.get("tool_name") or step.get("tool") or step.get("category") or "tool")
        vis = str(step.get("receipt_visibility") or "unconfirmed")
        if vis == "pending_at_turn_time" or step.get("end_observed") is False:
            # Old/preprojected records can carry stale result fields. Discard the
            # entire result side before deriving counters, summaries or diagnostics.
            stats["pending_at_turn_time"] += 1
            stats["unknown"] += 1
            continue
        if vis in {"ui_confirmed", "backend_returned_only"}:
            stats[vis] += 1
        outcome = "error" if step.get("is_error") is True else str(step.get("outcome") or "unknown")
        stats[outcome if outcome in ("success", "error") else "unknown"] += 1
        writes = [str(p) for p in step.get("write_paths") or () if p]
        reads = [str(p) for p in step.get("read_paths") or () if p]
        auto_reads = [p for p in reads if _is_auto_rule_path(p)]
        for path in auto_reads:
            if path not in stats["auto_rule_reads_excluded"]:
                stats["auto_rule_reads_excluded"].append(path)
        skill_reads = [p for p in reads if "skill.md" in p.casefold()]
        # write_paths can be extracted from the invocation before there is a
        # result. A failed or ambiguous command proves only what it targeted.
        if outcome == "success":
            stats["writes"] += len(writes)
        arguments = step.get("arguments")
        command = step.get("command")
        if not command and isinstance(arguments, dict):
            command = arguments.get("cmd") or arguments.get("command")
        eligible = vis in {"ui_confirmed", "backend_returned_only"}
        has_store = evidence is not None and evidence.available
        missing = []
        if (eligible and not command and step.get("arguments_ref")
                and tool.rsplit(".", 1)[-1].replace("_", "").lower() in SHELL_TOOLS):
            if has_store:
                command = evidence.compact_field(step, "arguments")
            else:
                missing.append("command arguments")
        is_test = isinstance(command, str) and _test_invocation(tool, command, outcome)
        test_result = {"success": "passed", "error": "failed"}.get(outcome) if is_test else None
        if isinstance(command, str) and _node_test_pipeline(tool, command):
            is_test = True
            test_result = None
            if outcome in ("success", "error"):
                if "result" in step:
                    test_result = _node_summary_verdict(step["result"])
                elif eligible and step.get("result_ref"):
                    if has_store:
                        test_result = evidence.compact_field(step, "node_summary") or None
                    else:
                        missing.append("runner summary")
        if test_result is not None:
            stats["tests_" + test_result] += 1
        required = bool(outcome == "error" or writes or is_test or skill_reads or auto_reads
                        or vis == "backend_returned_only")
        entry = {"ordinal": idx, "tool": tool, "outcome": outcome, "receipt_visibility": vis,
                 "test_invocation": is_test, "test_result": test_result}
        summary = command or step.get("summary")
        if summary:
            entry["summary"] = str(summary) if required else _clip(str(summary), 120)
        if writes:
            entry["write_paths"] = writes
        if skill_reads:
            entry["skill_reads"] = skill_reads
        if auto_reads and not writes and not skill_reads:
            entry["auto_injected_excluded"] = True
        if outcome == "error":
            detail = _error_diagnostic(step)
            if eligible and step.get("result_ref") and "result" not in step:
                if has_store:
                    stored = evidence.compact_field(step, "result")
                    if stored and stored != detail:
                        detail = " ".join(filter(None, (detail, stored)))
                else:
                    missing.append("error diagnostic")
            if detail:
                entry["diagnostic"] = detail
        if missing:
            entry["missing_external_fields"] = missing
        (important if required or missing else routine).append(entry)
    spare = max(0, max_highlight - len(important))
    entries = important + (routine[-spare:] if spare else [])
    return sorted(entries, key=lambda e: e["ordinal"]), stats


def _extract_skill_invocations(row: dict) -> list[str]:
    raw = row.get("user_skill_invocations") or []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, dict) and item.get("name") and item.get("source") != "builtin":
            out.append(str(item["name"]))
    return list(dict.fromkeys(out))


def _projection(row: dict, idx: int, *, hidden: bool = False, evidence: SnapshotEvidence | None = None) -> TurnView:
    gap = _is_metadata_only_turn(row) or hidden
    highlights, stats = _summarize_steps(row.get("steps") or [], evidence=evidence)
    return TurnView(
        turn_index=idx, event_id=row["event_id"], timestamp=row.get("timestamp"),
        user_text="" if gap else str(row.get("user_text") or ""),
        user_text_status=str(row.get("user_text_status") or ("metadata_only" if gap else "complete")),
        evidence_status="unscorable_evidence_gap" if gap else "scorable",
        answer_parts=list(row.get("answer_parts") or []),
        attached_files=list(row.get("attached_files") or []),
        image_count=int(row.get("image_count") or 0),
        assistant_text="" if gap else str(row.get("assistant_text") or ""),
        context_before_messages=list(row.get("context_before_messages") or []),
        steps_summary=highlights, step_stats=stats,
        human_gates=[{k: g.get(k) for k in ("kind", "decision", "human_resolution", "prompt", "question")}
                     for g in row.get("human_gates") or []],
        possible_text_sources=list(row.get("possible_text_sources") or []),
        delegated_predecessor=row.get("delegated_predecessor"),
        user_skill_invocations=_extract_skill_invocations(row),
        native_turn_id=row.get("native_turn_id"), context_status=row.get("context_status"),
    )


def index_session_turns(sessions: list[dict]) -> dict[str, dict]:
    """Index by reference once for a snapshot, including non-counting ancestors."""
    return {t["event_id"]: t for s in sessions for turns in (s["turns"], s.get("context_only_turns", ()))
            for t in turns if t.get("event_id")}


def build_session_view(
    sessions: list[dict],
    session: dict,
    *,
    d5_context: dict | None = None,
    owners_by_event: dict[str, dict] | None = None,
    repeated_inputs: dict[tuple[str, str, int], PriorInputMatch] | None = None,
    evidence: SnapshotEvidence | None = None,
) -> SessionView:
    """Materialize each decision against its own branch and submission time.

    A prior evidence record is shared by reference while its observable content stays
    the same. Later results can update a later decision without altering earlier ones.
    """
    client, sid = str(session["client"]), str(session["session_id"])
    turns_raw = session.get("turns") or []
    if repeated_inputs is None:
        repeated_inputs = index_repeated_inputs(sessions) if len(sessions) > 1 else {}
    if session.get("context_path"):
        owners = owners_by_event if owners_by_event is not None else index_session_turns(sessions)
        conversation = session
    else:
        # Old/portable snapshots still have chronological owned turns, but no fork map.
        turns_raw = [{**t, "event_id": t.get("event_id") or f"turn-{i}"} for i, t in enumerate(turns_raw, 1)]
        owners = {t["event_id"]: t for t in turns_raw}
        conversation = {**session, "turns": turns_raw, "context_path": [{"event_id": e} for e in owners]}
    owned = {t["event_id"]: i for i, t in enumerate(turns_raw, 1)}
    shared_records: dict[PriorEvidence, PriorEvidence] = {}
    views: list[TurnView] = []
    for idx, turn in enumerate(turns_raw, 1):
        path = branch_context([conversation], client, sid, turn["event_id"], owners_by_event=owners,
                              include_execution_evidence=True, at_submission=True)
        current = _projection(path[-1], idx, hidden=session.get("text_observed") is False, evidence=evidence)
        current.as_of_submission = True
        # L1 may store a whole untimed assistant reply on the target row. It follows
        # this human submission and may enter the next decision's branch as background.
        current.assistant_text = ""
        prior = []
        receipt_hashes: set[str] = set()
        for ancestor in path[:-1]:
            eid = ancestor["event_id"]
            source_idx = owned.get(eid)
            v = _projection(ancestor, source_idx or 0, evidence=evidence)
            if len(current.user_text) >= MACHINE_BLOCK_MIN:
                for step in ancestor.get("steps", ()):
                    ref = step.get("result_ref") or {}
                    if ref.get("sha256"):
                        receipt_hashes.add(ref["sha256"])
                    value = step.get("result")
                    if isinstance(value, str) and len(value) >= MACHINE_BLOCK_MIN:
                        receipt_hashes.add(hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest())
            inherited = ""
            if source_idx is None:
                inherited = _render_human_content(v)
            machine = _render_machine_content(v)
            record = PriorEvidence(eid, source_idx, inherited, machine)
            prior.append(shared_records.setdefault(record, record))
        current.prior_evidence = tuple(prior)
        current.user_text = _fold_confirmed_receipts(current.user_text, receipt_hashes)
        match = repeated_inputs.get((client, sid, idx))
        if (match and current.evidence_status == "scorable" and not current.possible_text_sources
                and current.user_text == turn.get("user_text")):
            current.prior_input_match = match.description
        # Without a comparable time an old snapshot cannot establish that a gate
        # was resolved by this decision. Human text and pre-submission context remain.
        current.human_gates = [g for g, raw in zip(current.human_gates, path[-1].get("human_gates") or [])
                               if raw.get("resolved_at") and current.timestamp]
        views.append(current)

    blind_spots: list[str] = []
    if client in WEB_BLIND_SPOT_CLIENTS:
        blind_spots.append("d5_projects_or_custom_instructions_not_in_export")

    project_openings = set()
    unverified_attachment_openings = set()
    project_meta = session.get("claude_project_context") or {}
    if client == "claude_chat" and project_meta.get("membership") == "confirmed":
        blind_spots.append("claude_project_instructions_unavailable_at_decision")
        project_openings = {i for i, raw in enumerate(turns_raw, 1) if raw.get("parent_status") == "root"}
    elif client == "claude_chat" and project_meta.get("membership") != "none":
        # Older snapshots did not retain the native association field. An explicitly
        # empty submitted text plus an attachment proves delivery of material only.
        unverified_attachment_openings = {
            i for i, (raw, turn) in enumerate(zip(turns_raw, views), 1)
            if raw.get("parent_status") == "root" and not turn.user_text.strip() and not turn.answer_parts
            and (turn.attached_files or turn.image_count or raw.get("attachment_count"))
        }

    return SessionView(
        client=client,
        session_id=sid,
        turns=views,
        workspace=session.get("workspace_path") or session.get("workspace"),
        started_at=session.get("started_at"),
        title=session.get("title"),
        source_blind_spots=blind_spots, project_openings=project_openings,
        unverified_attachment_openings=unverified_attachment_openings,
        d5_context=d5_context or {},
    )


def build_calibration_view(sample: dict, case: dict | None = None) -> tuple[SessionView, list[int], dict]:
    """Adapt a sample/paired_case from `docs/CALIBRATION_SAMPLES.json` into the exact `SessionView` contract.

    Returns `(session_view, target_turn_indices, expected_bundle)` where `target_turn_indices`
    correspond to the sample's `turns` (distinct from `prev_turns` and `next_turns`).
    """
    node = case or sample
    ctx = node["branch_context"]
    prev_turns = list(ctx.get("prev_turns") or [])
    main_turns = list(ctx.get("turns") or [])
    next_turns = list(ctx.get("next_turns") or [])
    all_raw = [*prev_turns, *main_turns, *next_turns]

    # Map original calibration turn_index -> contiguous 1..N while keeping a lookup map.
    orig_to_seq: dict[int, int] = {}
    views: list[TurnView] = []
    for seq, raw in enumerate(all_raw, 1):
        orig_idx = int(raw.get("turn_index", seq))
        orig_to_seq[orig_idx] = seq
        meta_only = _is_metadata_only_turn(raw)
        steps_summary, step_stats = _summarize_steps(raw.get("steps") or [])
        views.append(
            TurnView(
                turn_index=seq,
                event_id=f"cal-{node.get('case_id') or sample['sample_id']}-{seq}",
                timestamp=raw.get("timestamp"),
                user_text="" if meta_only else str(raw.get("user_text") or ""),
                user_text_status=str(raw.get("user_text_status") or ("metadata_only" if meta_only else "complete")),
                evidence_status="unscorable_evidence_gap" if meta_only else "scorable",
                answer_parts=list(raw.get("answer_parts") or []),
                attached_files=[str(p) for p in (raw.get("attached_files") or [])],
                image_count=int(raw.get("image_count") or 0),
                assistant_text="" if meta_only else str(raw.get("assistant_summary") or raw.get("assistant_text") or ""),
                context_before_messages=list(raw.get("context_before_messages") or []),
                steps_summary=steps_summary,
                step_stats=step_stats,
                human_gates=list(raw.get("human_gates") or []),
                possible_text_sources=list(raw.get("possible_text_sources") or []),
                delegated_predecessor=raw.get("delegated_predecessor"),
                user_skill_invocations=_extract_skill_invocations(raw),
            )
        )

    main_seq_indices = [
        orig_to_seq[int(raw.get("turn_index", i))]
        for i, raw in enumerate(main_turns, len(prev_turns) + 1)
    ]
    sample_id = str(node.get("case_id") or sample["sample_id"])
    view = SessionView(
        client=str(sample.get("client") or "codex"),
        session_id=f"cal-{sample_id}",
        turns=views,
        is_calibration=True,
        calibration_meta={
            "sample_id": sample_id,
            "domain": sample.get("domain"),
            "user_cohort": sample.get("user_cohort"),
            "orig_to_seq": orig_to_seq,
            "seq_to_orig": {v: k for k, v in orig_to_seq.items()},
            "prev_seq_indices": list(range(1, len(prev_turns) + 1)),
            "main_seq_indices": main_seq_indices,
            "next_seq_indices": list(range(len(prev_turns) + len(main_turns) + 1, len(all_raw) + 1)),
        },
    )
    expected = {
        "expected_l2": node["expected_l2"],
        "expected_l3": node["expected_l3"],
    }
    return view, main_seq_indices, expected


def _format_compact_steps(turn: TurnView) -> list[str]:
    """Render high-signal tool evidence compactly without routine step JSON boilerplate."""
    if turn.step_stats.get("total", 0) <= 0:
        return []
    lines: list[str] = []
    st_summary = {
        k: turn.step_stats[k]
        for k in (
            "total",
            "success",
            "error",
            "writes",
            "tests_passed",
            "tests_failed",
            "ui_confirmed",
            "backend_returned_only",
            "pending_at_turn_time",
            "auto_rule_reads_excluded",
        )
        if turn.step_stats.get(k)
    }
    lines.append(f"[TOOL_STATS]: {json.dumps(st_summary, ensure_ascii=False)}")

    details = []
    ordinary = None
    for step in turn.steps_summary:
        tool = str(step.get("tool") or "tool")
        vis = str(step.get("receipt_visibility") or "unconfirmed")
        if vis == "pending_at_turn_time":
            continue
        outcome = str(step.get("outcome") or "unknown")
        summary = str(step.get("summary") or "")
        vis_tag = f"[{vis}]" if vis != "ui_confirmed" else ""
        writes = step.get("write_paths") or []
        if outcome == "error":
            label = "ERR"
        elif step.get("test_invocation"):
            result = step.get("test_result", "passed" if outcome == "success" else None)
            label = "TEST[ok]" if result == "passed" else f"TEST[{result or 'unconfirmed'}]"
        elif writes:
            label = "WRITE" if outcome == "success" else "WRITE_ATTEMPT"
        elif step.get("skill_reads"):
            label = "SKILL"
            summary = ", ".join(step["skill_reads"])
        elif step.get("auto_injected_excluded"):
            label = "AUTO_RULE_EXCLUDED"
        else:
            label = "STEP"
        if label == "STEP" and vis != "backend_returned_only" and not step.get("missing_external_fields"):
            ordinary = f"  - {label}{vis_tag}({tool}): {summary}"
            continue
        parts = [f"  - {label}{vis_tag}({tool}): {summary}",
                 f"outcome={outcome} receipt_visibility={vis}"]
        if step.get("ordinal") is not None:
            parts.append(f"step={step['ordinal']}")
        if writes:
            prefix = "WRITES: " if outcome == "success" else "WRITE_TARGETS_UNCONFIRMED: "
            parts.append(prefix + ", ".join(writes))
        if step.get("test_result"):
            parts.append("test=" + step["test_result"])
        if step.get("diagnostic"):
            parts.append("diagnostic=" + step["diagnostic"])
        if step.get("missing_external_fields"):
            parts.append("external_payload_missing=" + ", ".join(step["missing_external_fields"]))
        details.append(" | ".join(parts))
    lines.extend(details or ([ordinary] if ordinary else []))
    return lines


def _render_human_content(turn: TurnView) -> str:
    lines = []
    if turn.possible_text_sources:
        lines.append(f"[ATTRIBUTION_GUARD: possible_text_sources={json.dumps(turn.possible_text_sources, ensure_ascii=False)}]")
    if turn.delegated_predecessor:
        lines.append(f"[DELEGATED_PREDECESSOR: {json.dumps(turn.delegated_predecessor, ensure_ascii=False)}]")
    if turn.user_skill_invocations:
        lines.append(f"[HARNESS_CONFIRMED_HUMAN_SKILLS]: {', '.join(turn.user_skill_invocations)}")
    if turn.attached_files:
        lines.append(f"[ATTACHED_FILES]: {', '.join(str(p) for p in turn.attached_files)}")
    if turn.image_count:
        lines.append(f"[IMAGE_COUNT]: {turn.image_count}")
    if turn.answer_parts:
        lines.append(f"[STRUCTURED_ANSWER_OR_COMMENTS]: {json.dumps(turn.answer_parts, ensure_ascii=False)}")
    lines.append(f"HUMAN:\n{turn.user_text or '(empty text; see attachments/comments)'}")
    return "\n".join(lines)


def repeated_input_notes(turns: list[TurnView]) -> list[str]:
    """Only reveal relationships to a prior submission, never its text or identity."""
    return [f"[PRIOR_INPUT_MATCH #{turn.turn_index}] 与另一场较早的真人提交{turn.prior_input_match}。"
            for turn in turns if turn.prior_input_match]


def _render_machine_content(turn: TurnView, assistant_limit: int = 900) -> str:
    lines = _format_compact_steps(turn)
    if turn.human_gates:
        lines.append(f"[HUMAN_GATES]: {json.dumps(turn.human_gates, ensure_ascii=False)}")
    if turn.assistant_text:
        lines.append(f"ASSISTANT:\n{_clip(turn.assistant_text, assistant_limit)}")
    return "\n".join(lines)


def render_turn_block(
    turn: TurnView,
    *,
    role_tag: str = "TURN",
    assistant_limit: int = 900,
    include_response: bool = True,
) -> str:
    """Render all authored human text, including structured comments and constraints."""
    lines = [f"### [{role_tag} #{turn.turn_index}] (status={turn.evidence_status}, text_status={turn.user_text_status})"]
    if turn.evidence_status == "unscorable_evidence_gap":
        lines.append("[UNSCORABLE_EVIDENCE_GAP: metadata_only — no readable text/attachments]")
        return "\n".join(lines)
    lines.extend(f"[PRIOR_RUN_UNASSIGNED_ASSISTANT]: {m['text']}"
                 for m in turn.context_before_messages if m.get("text"))
    lines.append(_render_human_content(turn))
    if include_response:
        lines.append(_render_machine_content(turn, assistant_limit))
    return "\n".join(line for line in lines if line)


def render_decision_history(turns: list[tuple[str, TurnView]], *, cutoff: TurnView | None = None,
                            omit_prior_receipts: set[tuple[str, str]] | None = None) -> list[str]:
    """Render newly available machine evidence at the human submission where it is known.

    L3 supplies a single exact decision boundary. Siblings and later turns cannot
    enter that request, even when an L2 context pointer includes them.
    """
    if cutoff is not None and cutoff.as_of_submission:
        ancestors = {r[0] for r in cutoff.prior_evidence}
        turns = [(role, t) for role, t in turns if t.event_id in ancestors or t.event_id == cutoff.event_id]
    selected = {t.turn_index for _, t in turns}
    rendered = []
    seen: dict[str, tuple[str, str]] = {}
    for role, t in turns:
        for pos, record in enumerate(t.prior_evidence):
            eid, source_idx, inherited = record.event_id, record.source_index, record.inherited_human
            machine = record.execution
            if omit_prior_receipts and (eid, machine) in omit_prior_receipts:
                machine = f"[INPUT_LIMIT: 此历史机器回执未附，{len(machine)} 字符；原件保存在快照中。]"
            if source_idx is not None and source_idx not in selected and pos != len(t.prior_evidence) - 1:
                continue
            previous = seen.get(eid, ("", ""))
            if inherited and inherited != previous[0]:
                rendered.append(f"[INHERITED_READ_ONLY before #{t.turn_index}; no scoring index]\n{inherited}")
            if machine and machine != previous[1]:
                origin = f"#{source_idx}" if source_idx is not None else "inherited"
                rendered.append(f"[BRANCH_EVIDENCE from {origin} as of submission #{t.turn_index}]\n{machine}")
            seen[eid] = (inherited, machine)
        # Synthetic calibration rows encode replies in transcript order. A decision
        # must never see its own subsequent reply or the following human submission.
        include_response = cutoff is None or t.turn_index < cutoff.turn_index or t.as_of_submission
        rendered.append(render_turn_block(t, role_tag=role, include_response=include_response))
        # A later submission can inherit the exact machine block already printed
        # at its source turn. Retain any change in bytes or receipt visibility.
        if include_response and t.as_of_submission and t.evidence_status != "unscorable_evidence_gap":
            direct = _render_machine_content(t)
            if direct:
                inherited, _ = seen.get(t.event_id, ("", ""))
                seen[t.event_id] = (inherited, direct)
    return rendered


def load_snapshot_sessions(
    snapshot_dir: Path | str, *, project_session: Callable[[dict], dict] | None = None,
) -> tuple[list[dict], dict, str]:
    """Load `canonical_sessions.jsonl`, `raw_telemetry.json` (if present), and `manifest_sha256`."""
    folder = Path(snapshot_dir)
    canon_path = folder / "canonical_sessions.jsonl"
    raw_path = folder / "raw_telemetry.json"
    manifest_path = folder / "manifest.json"
    manifest_bytes = manifest_path.read_bytes() if manifest_path.is_file() else b""
    declarations = json.loads(manifest_bytes).get("files", {}) if manifest_bytes else {}
    canonical_hash = hashlib.sha256()
    sessions = []
    with canon_path.open("rb") as stream:
        for line in stream:
            canonical_hash.update(line)
            if line.strip():
                row = json.loads(line)
                # Verify the original bytes for snapshot identity, but only expose sanitized
                # in-memory values to semantic processing, including historical snapshots.
                safe = redact_record(row)
                sessions.append(project_session(safe) if project_session is not None else safe)
    raw_bytes = raw_path.read_bytes() if raw_path.exists() else None
    actual = {canon_path.name: canonical_hash.hexdigest(),
              raw_path.name: hashlib.sha256(raw_bytes).hexdigest() if raw_bytes is not None else None}
    bound = bool(manifest_bytes)
    for name, digest in actual.items():
        expected = (declarations.get(name) or {}).get("sha256")
        if expected is not None and expected != digest:
            raise ValueError(f"Snapshot hash mismatch for {name}")
        if digest is not None and not expected:
            bound = False
    sidecar_present = (folder / EVIDENCE_STORE_FILENAME).is_file()
    if bool(declarations.get(EVIDENCE_STORE_FILENAME)) != sidecar_present:
        bound = False
    if bound:
        identity = hashlib.sha256(manifest_bytes).hexdigest()
    else:
        identity = hashlib.sha256(manifest_bytes + json.dumps([actual, sidecar_present], sort_keys=True).encode()).hexdigest()
    return sessions, redact_record(json.loads(raw_bytes)) if raw_bytes is not None else {}, identity
