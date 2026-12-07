"""Cowork stores a native transcript, SDK audit stream, and desktop metadata for a conversation."""
import json
from pathlib import Path

from . import claude_code
from ._transcript import count, rows, utc
from .common import make_turn


def _metadata(path, audit):
    try:
        obj = json.loads(path.read_bytes())
        return obj if isinstance(obj, dict) else {}
    except (ValueError, OSError):
        count(audit, "unreadable_metadata")
        return {}


def _desktop_meta(app, home, audit):
    root = app / "claude-code-sessions"
    for p in sorted(root.glob("*/*/*.json")):
        audit["claimed_paths"].append(str(p))
        item = _metadata(p, audit)
        sid = item.get("cliSessionId")
        if isinstance(sid, str) and "/" not in sid:
            key = "code_index_has_native_body" if any((home/".claude/projects").glob("*/"+sid+".jsonl")) else "code_index_no_visible_body"
            count(audit, key)


def _merged(native, mirror, audit):
    items = list(rows(native, audit)) if native is not None else []
    ids = {r.get("uuid") for r in items if r.get("uuid")}
    observed = []
    terminal_ids = set()
    if mirror.is_file():
        for r in rows(mirror, audit):
            if r.get("parent_tool_use_id"):
                continue
            if r.get("type") == "result":
                uid = r.get("uuid")
                if uid and uid in terminal_ids:
                    continue
                if uid:
                    terminal_ids.add(uid)
                count(audit, "sdk_terminal_receipts")
                if r.get("is_error") is True:
                    count(audit, "sdk_terminal_errors")
                if type(r.get("duration_api_ms")) in (int, float) and r["duration_api_ms"] == 0:
                    count(audit, "sdk_terminal_zero_api_duration")
                continue
            if r.get("type") not in ("assistant", "user"):
                continue
            if r.get("uuid") and r["uuid"] in ids:
                count(audit, "mirrored_rows_suppressed")
                continue
            ts = utc(r.get("_audit_timestamp") or r.get("timestamp"))
            if ts:
                observed.append(dict(r, timestamp=ts))
                count(audit, "distinct_audit_rows")
    if not observed:
        return items
    # Stable order at coincident instants; projection UUIDs establish native ownership.
    return sorted([*items, *observed], key=lambda r: utc(r.get("timestamp")) or "")


def _parse_group(d, audit, spawned, usage_ids):
    metadata_file = d.with_suffix(".json")
    meta = _metadata(metadata_file, audit) if metadata_file.is_file() else {}
    mirrors = d / "audit.jsonl"
    paths = sorted((d / ".claude/projects").rglob("*.jsonl"))
    for p in [*paths, mirrors, metadata_file]:
        if p.is_file():
            audit["claimed_paths"].append(str(p))
    native = []
    for p in paths:
        if "subagents" in p.relative_to(d).parts or p.name.startswith("agent-"):
            count(audit, "subagent_files")
        else:
            native.append(p)
    cli_id = meta.get("cliSessionId")
    main = next((p for p in native if p.stem == cli_id), native[0] if len(native)==1 else None)
    chosen = [*native] if main else [*native, None]
    if any(meta.get(k) for k in ("isScheduledTask", "scheduledTaskId", "parentSessionId", "isSubagent")):
        count(audit, "machine_sessions")
        return
    for src in chosen:
        if src is main:
            source = src or mirrors
            recs = _merged(src, mirrors, audit)
            session = claude_code._parse_file(source, audit, spawned, usage_ids, records=recs)
            if not session and not recs and isinstance(meta.get("initialMessage"), str) and meta["initialMessage"].strip():
                ts = utc(meta.get("createdAt"))
                if ts:
                    turn = make_turn(ts, meta["initialMessage"], meta.get("model"))
                    session = dict(turns=[turn], started_at=ts, ended_at=ts, source_path=str(metadata_file))
                    count(audit, "metadata_initial_turns")
            if session:
                session["session_id"] = cli_id or (src.stem if src else d.name)
                session["title"] = meta.get("title") or session.get("title")
                folders = meta.get("userSelectedFolders")
                if isinstance(folders,list) and len(folders)==1 and isinstance(folders[0],str):
                    session["workspace_path"] = folders[0]
        else:
            session = claude_code._parse_file(src, audit, spawned, usage_ids)
        if session:
            session["client"] = "claude_cowork"
            yield session


def parse(home: Path, audit: dict):
    apps = [home / "Library/Application Support" / name for name in ("Claude","Claude-3p")]
    apps.extend([home/".config/Claude",home/"AppData/Roaming/Claude"])
    audit["claimed_paths"] = []
    audit["protected_roots"] = [str(p) for p in apps if p.is_dir()]
    groups, spawned, usage_ids = [], {}, set()
    for app in apps:
        _desktop_meta(app,home,audit)
        root = app / "local-agent-mode-sessions"
        folders = {p if p.is_dir() else p.with_suffix("") for p in root.glob("*/*/local_*")
                   if p.is_dir() or p.suffix==".json"}
        groups.extend(sorted(folders))
    audit.update(available=bool(groups), session_folders=len(groups))
    for group in groups:
        yield from _parse_group(group, audit, spawned, usage_ids)
    audit["distinct_usage_ids_across_files"] = len(usage_ids)
