"""Qoder IDE's session_meta / user / assistant / progress transcript (Qoder Hooks spec)."""
import json
from pathlib import Path

from ._journal import grouped_sessions, observed_until
from ._transcript import add_text, count, parts, rows, utc
from .claude_code import _human_text
from .common import finish_step, make_step, make_turn


def _header(row):
    data = row.get("data")
    return (row.get("type") == "session_meta" and isinstance(row.get("sessionId"), str)
            and bool(row["sessionId"]) and isinstance(data, dict)
            and data.get("meta_type") == "session_info")


def matches_discovered(path, head):
    if not head.lstrip().startswith(b"{") or b'"session_meta"' not in head:
        return False
    for line in head.splitlines():
        if line.strip():
            try:
                obj = json.loads(line)
            except (UnicodeError, ValueError):
                return False
            return isinstance(obj, dict) and _header(obj)
    return False


def read_discovered(path, audit):
    stream = rows(path, audit)
    header = next(stream, {})
    if not _header(header):
        count(audit, "unrecognized_headers")
        return
    info = header["data"].get("content")
    if "subagents" in path.parts or (isinstance(info, dict) and info.get("session_type") == "subagent"):
        count(audit, "subagent_files")
        return
    sid = header["sessionId"]
    cwd = header.get("cwd")
    turns, calls, uuids = [], {}, set()
    current = None
    for row in stream:
        if row.get("sessionId") not in (None, sid) or row.get("isSidechain"):
            count(audit, "foreign_or_sidechain_rows")
            continue
        typ = row.get("type")
        msg = row.get("message")
        if typ not in ("user", "assistant") or not isinstance(msg, dict) or msg.get("role", typ) != typ:
            continue
        uuid = row.get("uuid")
        if isinstance(uuid, str):
            if uuid in uuids:
                count(audit, "duplicate_rows")
                continue
            uuids.add(uuid)
        cwd = cwd or row.get("cwd")
        ts = utc(row.get("timestamp"))
        content = msg.get("content")
        blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
        if typ == "user":
            results = [b for b in blocks if b.get("type") == "tool_result"]
            if results:
                for result in results:
                    rid = result.get("tool_use_id")
                    pair = calls.get(rid) if isinstance(rid, str) else None
                    if not pair:
                        count(audit, "unmatched_tool_results")
                        continue
                    step, owner = pair
                    if isinstance(result.get("is_error"), bool):
                        finish_step(step, result.get("content"), failed=result["is_error"])
                    if ts:
                        step["ended_at"] = ts
                        observed_until(owner, ts)
                # The Qoder spec distinguishes user prompts from result envelopes.
                # Treat any incidental text alongside a receipt as tool data.
                continue
            if row.get("isMeta") or row.get("isCompactSummary"):
                continue
            text, images, files = parts(content)
            text = _human_text(text)
            if text.strip() or images or files:
                current = make_turn(ts, text)
                current.update(user_message_id=uuid, image_count=images, attached_files=files)
                turns.append(current)
            continue
        if not current:
            continue
        if isinstance(msg.get("model"), str):
            current["model_name"] = msg["model"]
        # The public IDE transcript specification does not define a usage ledger.
        if msg.get("usage"):
            count(audit, "unverified_usage_payloads")
        add_text(current, parts(content)[0], ts, uuid, row.get("parentUuid"))
        observed_until(current, ts)
        for b in blocks:
            if b.get("type") != "tool_use" or not isinstance(b.get("name"), str):
                continue
            cid = b.get("id")
            if isinstance(cid, str) and cid in calls:
                continue
            if not ts:
                count(audit, "untimed_calls")
            name = b["name"]
            canonical = {"search_replace": "Edit", "run_in_terminal": "exec_command"}.get(name, name)
            step = make_step(canonical, b.get("input", {}), ts, row.get("cwd") or cwd, cid)
            step.update(tool_name=name, start_observed=bool(ts))
            current["steps"].append(step)
            if isinstance(cid, str):
                calls[cid] = step, current
    if not turns:
        count(audit, "no_human_input_files")
        return
    yield from grouped_sessions(dict(client="qoder_ide", session_id=sid, source_path=str(path), workspace_path=cwd), turns, audit)


def parse(home: Path, audit: dict):
    base = home / ".qoder"
    audit.update(available=base.is_dir(), claimed_paths=[], protected_roots=[str(base)] if base.is_dir() else [])
    for path in sorted((base / "projects").glob("*/transcript/*.jsonl")):
        audit["claimed_paths"].append(str(path))
        yield from read_discovered(path, audit)
