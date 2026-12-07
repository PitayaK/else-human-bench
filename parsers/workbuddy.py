"""Tencent WorkBuddy desktop task journals. The sessions DB supplies metadata only."""
import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from ._local_sqlite import read_database
from ._journal import add_counts, grouped_sessions, header_rows, observed_until
from ._transcript import add_text, count, parts, rows, utc
from .common import finish_step, make_step, make_turn, usage

_DIRS = {".workbuddy", ".workbuddy-ai"}
_REMINDER = re.compile(r"<system-reminder\b[^>]*>.*?</system-reminder>", re.S)
_QUERY = re.compile(r"^\s*<user_query>(.*?)</user_query>\s*$", re.S)
_FAILURE = {"error", "failure", "failed", "cancelled", "canceled"}


def _dict(obj):
    return obj if isinstance(obj, dict) else {}


def _stamp(value):
    # WorkBuddy's native numeric timestamp is in milliseconds, including small
    # epoch values in exported protocol fixtures.
    if type(value) in (int, float):
        try:
            return datetime.fromtimestamp(value / 1000, timezone.utc).isoformat(timespec="microseconds")
        except (OverflowError, OSError, ValueError):
            return None
    return utc(value)


def matches_discovered(path, head):
    if not head.lstrip().startswith(b"{") or path.suffix.lower() != ".jsonl":
        return False
    known_path = bool(_DIRS.intersection(path.parts))
    if any(part.lower().startswith(".codebuddy") for part in path.parts):
        return False
    for obj in header_rows(head):
        provider = _dict(obj.get("providerData"))
        if (obj.get("type") in {"message", "reasoning", "function_call", "function_call_result"}
                and isinstance(provider.get("conversationRequestId"), str)
                and ("messageId" in provider or "requestModelId" in provider)
                and "id" in obj):
            return True
        if (known_path and obj.get("type") == "message" and obj.get("role") in {"user", "assistant"}
                and isinstance(obj.get("sessionId"), str) and "content" in obj):
            return True
    return False


def _message_parts(content):
    blocks = []
    for item in content if isinstance(content, list) else []:
        if not isinstance(item, dict):
            continue
        typ = item.get("type")
        if typ in {"input_text", "output_text"}:
            blocks.append({"type":"text", "text":item.get("text")})
        elif typ in {"input_image", "input_file"}:
            blocks.append({**item, "type":"image" if typ == "input_image" else "file"})
        else:
            blocks.append(item)
    return parts(blocks if isinstance(content, list) else content)


def _native_usage(row, provider):
    raw = _dict(provider.get("rawUsage"))
    billed = _dict(_dict(row.get("message")).get("usage")) or _dict(provider.get("usage")) or raw
    def number(*values):
        return next((v for v in values if type(v) is int and v >= 0), None)
    inp = number(billed.get("input_tokens"), billed.get("inputTokens"), billed.get("prompt_tokens"), raw.get("prompt_tokens"))
    out = number(billed.get("output_tokens"), billed.get("outputTokens"), billed.get("completion_tokens"), raw.get("completion_tokens"))
    total = number(billed.get("total_tokens"), billed.get("totalTokens"), raw.get("total_tokens"))
    read = number(billed.get("cache_read_input_tokens"), raw.get("cache_read_input_tokens"),
                  raw.get("prompt_cache_hit_tokens"), _dict(raw.get("prompt_tokens_details")).get("cached_tokens"))
    write = number(billed.get("cache_creation_input_tokens"), raw.get("cache_creation_input_tokens"),
                   raw.get("prompt_cache_write_tokens"))
    if total is None:
        # Without a receipt total, cache-inclusive and exclusive input are ambiguous.
        if inp is not None and out is not None and not (read or write):
            total = inp + out
        else:
            return None
    if inp is not None and out is not None:
        if read is not None and write is not None and inp + out == total and inp >= read + write:
            return usage(inp - read - write, read, write, out)
        # A separate cache category can be recovered when the recorded input and
        # observed cache categories exhaust the authoritative total. If the
        # input may be cache-inclusive and a cache field is absent, keep total only.
        if (inp + (read or 0) + (write or 0) + out == total and
                ((read is not None and write is not None) or (read or write) or inp == 0)):
            return usage(inp, read or 0, write or 0, out)
    return usage(None, None, None, None, total, False)


def _metadata(root, audit):
    db_file = root / "workbuddy.db"
    meta, machines = {}, set()
    unknown_automation_index = False
    if not db_file.is_file():
        return meta, machines, False
    audit.setdefault("claimed_paths", []).append(str(db_file))
    try:
        with read_database(db_file, audit) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "sessions" in tables:
                fields = {r[1] for r in db.execute("PRAGMA table_info(sessions)")}
                chosen = [k for k in ("id", "cwd", "user_id", "title", "custom_title") if k in fields]
                if "id" in chosen:
                    for row in db.execute("SELECT " + ",".join(chosen) + " FROM sessions"):
                        meta[row["id"]] = dict(row)
            if "automation_runs" in tables:
                fields = {r[1] for r in db.execute("PRAGMA table_info(automation_runs)")}
                if "runs_json" in fields:
                    for (value,) in db.execute("SELECT runs_json FROM automation_runs"):
                        try:
                            runs = json.loads(value or "[]")
                        except (ValueError, TypeError):
                            count(audit, "malformed_automation_indexes")
                            unknown_automation_index = True
                            continue
                        if isinstance(runs, list):
                            machines.update(item["conversationId"] for item in runs if isinstance(item, dict)
                                            and isinstance(item.get("conversationId"), str))
    except (OSError, sqlite3.DatabaseError):
        count(audit, "unreadable_workbuddy_database")
        return meta, machines, True
    owners = {m["user_id"] for m in meta.values() if m.get("user_id")}
    return meta, machines, len(owners) > 1 or unknown_automation_index


def _read(path, audit, meta, machines, unverified):
    sid = None
    cwd = None
    title = None
    current = None
    turns, calls, receipts = [], {}, {}
    models_by_response = {}
    owners, seen_users, seen_answers = {}, set(), set()
    if "subagents" in path.parts or path.name.startswith("agent-") or path.stem in machines:
        count(audit, "machine_session_files")
        return
    for row in rows(path, audit):
        typ = row.get("type")
        if typ not in ("message", "function_call", "function_call_result", "reasoning", "ai-title"):
            continue
        if any(row.get(key) is not None and not isinstance(row[key], str)
               for key in ("sessionId", "id", "parentId", "callId", "role", "status")):
            count(audit, "malformed_journal_rows")
            continue
        provider = _dict(row.get("providerData"))
        if provider.get("isCompactInternal") or provider.get("skipRun") or provider.get("agent") == "compact" or row.get("isSidechain"):
            count(audit, "internal_or_sidechain_rows")
            continue
        native_sid = row.get("sessionId")
        if isinstance(native_sid, str) and native_sid:
            if sid and native_sid != sid:
                count(audit, "foreign_session_rows")
                continue
            sid = native_sid
            if sid in machines:
                count(audit, "machine_session_files")
                return
        ts = _stamp(row.get("timestamp"))
        cwd = cwd or row.get("cwd")
        uid = row.get("id") if isinstance(row.get("id"), str) else None
        role = row.get("role")
        if typ == "ai-title":
            title = row.get("aiTitle") or title
            continue
        if typ == "message" and role == "user":
            if uid and uid in seen_users:
                continue
            seen_users.add(uid)
            text, images, files = _message_parts(row.get("content"))
            if _REMINDER.search(text):
                text = _REMINDER.sub("", text).strip()
            wrapped = _QUERY.fullmatch(text)
            if wrapped:
                text = wrapped[1]
            if not text.strip() and not images and not files:
                current = None
                continue
            current = make_turn(ts, text)
            current.update(user_message_id=uid, image_count=images, attached_files=files)
            turns.append(current)
            if uid:
                owners[uid] = current
            continue
        owner = owners.get(row["parentId"]) if row.get("parentId") else current
        if owner is None:
            continue
        if uid:
            owners[uid] = owner
        model = provider.get("model")
        if isinstance(model, str) and model:
            owner["model_name"] = model
        observed_until(owner, ts)
        if typ == "message" and role == "assistant" and (not uid or uid not in seen_answers):
            add_text(owner, _message_parts(row.get("content"))[0], ts, uid, row.get("parentId"))
            seen_answers.add(uid)
        elif typ == "function_call":
            cid, name = row.get("callId"), row.get("name")
            if not ts:
                count(audit, "untimed_calls")
            if isinstance(cid, str) and cid not in calls and isinstance(name, str):
                step = make_step(name, row.get("arguments", {}), ts, row.get("cwd") or cwd, cid)
                step["start_observed"] = bool(ts)
                owner["steps"].append(step)
                calls[cid] = step, owner
        elif typ == "function_call_result":
            pair = calls.get(row.get("callId"))
            if pair:
                step, caller = pair
                status = row.get("status")
                if status in {"success", "completed"} | _FAILURE:
                    finish_step(step, row.get("output",row.get("result",row.get("content"))), failed=status in _FAILURE)
                if ts:
                    step["ended_at"] = ts
                    observed_until(caller, ts)
            else:
                count(audit, "unmatched_tool_results")
        # A response can repeat its full usage on the assistant message and on
        # several sibling tool intents. The task-wide conversationRequestId is
        # shared by genuinely distinct responses and cannot identify a receipt.
        if (typ == "message" and role == "assistant") or typ == "function_call":
            mid = provider.get("messageId") or uid
            if isinstance(mid, str) and mid and isinstance(model, str) and model:
                models_by_response.setdefault(mid, set()).add(model)
            measured = _native_usage(row, provider)
            if measured:
                if not isinstance(mid, str) or not mid:
                    count(audit, "usage_without_response_id")
                    continue
                previous = receipts.get(mid)
                if previous:
                    count(audit, "repeated_response_usage")
                if previous is None or (measured["total_tokens"], measured["is_exact_split"]) >= (
                        previous[1]["total_tokens"], previous[1]["is_exact_split"]):
                    measured.update(is_single_request=True, timestamp=ts)
                    receipts[mid] = (previous[0] if previous else owner), measured
    if not turns:
        count(audit, "no_human_input_files")
        return
    for mid, (owner, measured) in receipts.items():
        models = models_by_response.get(mid, set())
        measured["model_name"] = next(iter(models)) if len(models) == 1 else None
        if len(models) > 1:
            count(audit, "conflicting_response_models")
        owner.setdefault("usage_events", []).append(measured)
        add_counts(owner["usage"], measured)
    sid = sid or path.stem
    entry = meta.get(sid, {})
    evidence = {"ownership_status":"unverified", "ownership_reason":"workbuddy_local_account_not_established"} if unverified else {}
    session = dict(client="workbuddy", session_id=sid, source_path=str(path),
                   workspace_path=cwd or entry.get("cwd"), title=entry.get("custom_title") or entry.get("title") or title,
                   **evidence)
    yield from grouped_sessions(session, turns, audit)


def read_discovered(path, audit):
    # The native index marks scheduled sessions and stores account associations.
    projects = next((p for p in path.parents if p.name == "projects"), None)
    if projects and (projects.parent.name in _DIRS or (projects.parent / "workbuddy.db").is_file()):
        meta, machines, unverified = _metadata(projects.parent, audit)
    else:
        meta, machines, unverified = {}, set(), False
    yield from _read(path, audit, meta, machines, unverified)


def parse(home: Path, audit: dict):
    roots = {home / item for item in _DIRS}
    configured = os.environ.get("WORKBUDDY_CONFIG_DIR")
    if configured and Path(configured).is_absolute() and home == Path.home().resolve():
        roots.add(Path(configured).expanduser().resolve())
    roots = sorted(p for p in roots if p.is_dir())
    audit.update(available=bool(roots), protected_roots=[str(p) for p in roots], claimed_paths=[])
    for root in roots:
        meta, machines, unverified = _metadata(root, audit)
        paths = sorted((root / "projects").glob("*/*.jsonl"))
        count(audit, "session_index_rows", len(meta))
        count(audit, "indexed_sessions_without_journal", len(set(meta) - {p.stem for p in paths}))
        for path in paths:
            audit["claimed_paths"].append(str(path))
            yield from _read(path, audit, meta, machines, unverified)
