"""Normalize provenance and separate dated, undated and unattributable records before L1."""
from collections import Counter, defaultdict
from parsers._material_objects import attach_material_objects
from .run_identity import run_boundary

SCHEMA_VERSION = 2
L1_REVISION = 4
CODEX_SOURCE_LABELS = {
    "rollout": "直接读取原始日志",
    "sqlite_history": "从 SQLite 历史投影读取",
    "rollout_with_sqlite_history": "从原始日志和 SQLite 合并恢复",
}


def _portable(path, home):
    if not isinstance(path, str) or not path:
        return path
    prefix = str(home) + "/"
    return "~/" + path[len(prefix):] if path.startswith(prefix) else path


def _body_status(turn, who, session):
    explicit = turn.get(who + "_text_status")
    if explicit:
        return explicit
    if who == "assistant" and any(m.get("content_status") == "source_truncated"
                                  for m in turn.get("messages", []) if m.get("role") == "assistant"):
        return "source_truncated"
    if (turn.get("text_observed") is False or session.get("text_observed") is False
            or session.get(who + "_text_observed") is False and not turn.get(who + "_text")):
        return "metadata_only"
    if turn.get(who + "_text"):
        return "visible"
    if who == "user" and (turn.get("image_count") or turn.get("attached_files") or
                          turn.get("document_count") or turn.get("attachment_count")):
        return "attachments_only"
    return "unknown"


def _source_paths(event, home):
    for field in ("source_locator", "result_locator"):
        loc = event.get(field)
        if isinstance(loc, dict):
            for key in ("path", "source_path"):
                if key in loc:
                    loc[key] = _portable(loc[key], home)


def prepare_sources(records, home):
    """Normalize source paths (never rewrite messages or the user's working directories)."""
    dated, undated, unattributed = [], [], []
    for s in records:
        s["schema_version"] = SCHEMA_VERSION
        if s.get("source_path"):
            s["source_path"] = _portable(s["source_path"], home)
        if s.get("source_paths"):
            s["source_paths"] = [_portable(path, home) for path in s["source_paths"]]
        for pos, turn in enumerate(s["turns"], 1):
            loc = turn.get("source_locator")
            if not isinstance(loc, dict):
                loc = {"record": loc} if loc is not None else {}
                turn["source_locator"] = loc
            if s.get("source_path"):
                loc.setdefault("path", s["source_path"])
            _source_paths(turn, home)
            loc.setdefault("client", s["client"])
            loc.setdefault("session_id", s["session_id"])
            if turn.get("user_message_id"):
                loc.setdefault("message_id", turn["user_message_id"])
            loc.setdefault("source_turn_ordinal", pos)
            for who in ("user", "assistant"):
                turn[who + "_text_status"] = _body_status(turn, who, s)
            if turn.get("tool_history_status") is None:
                # Complete history is a positive claim the native decoder must supply.
                turn["tool_history_status"] = "partial" if turn.get("steps") else "unknown"
            for step in turn.get("steps", []):
                _source_paths(step, home)
                attach_material_objects(step)
            for field in ("messages", "context_before_messages", "answer_parts", "execution_intervals", "model_intervals",
                          "pause_intervals", "human_gates", "control_events"):
                for event in turn.get(field, []):
                    _source_paths(event, home)
        for step in s.get("unassigned_steps", []):
            _source_paths(step, home)
            attach_material_objects(step)
        for field in ("unassigned_messages", "control_events"):
            for event in s.get(field, []):
                _source_paths(event, home)
        unknown_owner = s.get("ownership_status") == "unverified"
        timed = [t for t in s["turns"] if t.get("timestamp")]
        missing = [t for t in s["turns"] if not t.get("timestamp")]
        if not timed:
            s["time_status"] = "undated"
            (unattributed if unknown_owner else undated).append(s)
            continue
        if missing:
            dated_runs = {key for t in timed if (key := run_boundary(t)[0]) is not None}
            partial_runs = dated_runs.intersection(run_boundary(t)[0] for t in missing)
            if partial_runs:
                s["window_partial_native_runs"] = sorted(partial_runs, key=str)
            orphan = dict(s, turns=missing, time_status="undated", started_at=None, ended_at=None)
            # Session-level totals encompass both fragments. Preserve that scope and only
            # admit individually dated usage to the measurement window.
            pending = {}
            for field in ("usage", "usage_events", "unallocated_usage", "unallocated_usage_events"):
                if field in s:
                    pending[field] = s.pop(field)
                    orphan.pop(field, None)
            if pending:
                orphan["time_unplaced_session_usage"] = pending
            for field in ("unassigned_steps", "unassigned_messages", "unattributed_usage_by_message"):
                orphan.pop(field, None)
            (unattributed if unknown_owner else undated).append(orphan)
            s["turns"] = timed
            s["started_at"] = min(t["timestamp"] for t in timed)
            s["ended_at"] = max(t.get("ended_at") or t["timestamp"] for t in timed)
        s["time_status"] = "dated"
        (unattributed if unknown_owner else dated).append(s)
    return dated, undated, unattributed


def evidence_coverage(sessions):
    result = defaultdict(lambda: defaultdict(Counter))
    for s in sessions:
        fields = result[s["client"]]
        for t in s["turns"]:
            fields["user_text"][t.get("user_text_status", "unknown")] += 1
            fields["assistant_text"][t.get("assistant_text_status", "unknown")] += 1
            fields["tool_history"][t.get("tool_history_status", "unknown")] += 1
        fields["steps"]["unassigned_to_turn"] += len(s.get("unassigned_steps", []))
    return {client: {k: dict(v) for k, v in fields.items()} for client, fields in result.items()}
