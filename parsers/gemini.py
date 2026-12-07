"""Gemini Desktop role/time metadata, Gemini CLI recordings, and role-labelled exports."""
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ._local_sqlite import read_database
from ._transcript import add_text, add_usage, close_turn, count, touch, utc
from .common import make_step, finish_step, make_turn, usage

CORE_DATA_EPOCH = datetime(2001, 1, 1, tzinfo=timezone.utc)
TURN = re.compile(r"^## Turn [1-9][0-9]*\s*$", re.M | re.I)


def is_cli_header(obj):
    return (isinstance(obj, dict) and isinstance(obj.get("sessionId"), str)
            and isinstance(obj.get("projectHash"), str))


def is_markdown_export(text):
    return bool(re.match(r"^# [^\n]*\bGemini\b", text.lstrip("\ufeff"), re.I) and
                TURN.search(text) and re.search(r"^### User\s*$", text, re.M | re.I)
                and re.search(r"^### Gemini\s*$", text, re.M | re.I))


def matches_discovered(path, head):
    if head.startswith(b"SQLite format 3\0"):
        return path.name.startswith("ChatInfo") and path.suffix == ".store" or b"ZCHATMESSAGESTOREDMODEL" in head
    if path.suffix.lower() == ".md":
        return is_markdown_export(head.decode("utf-8-sig", "replace"))
    return (path.suffix.lower() in {".json", ".jsonl"} and head.lstrip().startswith(b"{") and
            b'"projectHash"' in head and b'"sessionId"' in head)


def _export(path, audit):
    text = path.read_text(encoding="utf-8-sig")
    if not is_markdown_export(text):
        count(audit, "unsupported_format")
        return
    turns = []
    # Only recognise role lines within labelled turn sections. Code fences can quote
    # headings and dialogue examples and are part of the author's literal message.
    section, role, fence = None, None, ""
    for line in text.splitlines(keepends=True):
        trimmed = line.strip()
        tick = re.match(r"^(`{3,}|~{3,})", trimmed)
        if not fence and TURN.fullmatch(trimmed):
            section, role = {}, None
            turns.append(section)
        elif not fence and section is not None and trimmed in {"### User", "### Gemini"}:
            role = trimmed[4:].lower()
            section.setdefault(role, [])
        elif section is not None and role:
            section[role].append(line)
        if tick:
            if not fence:
                fence = tick[1]
            elif trimmed.startswith(fence) and not trimmed.strip(fence[0]):
                fence = ""
    result = []
    for turn in turns:
        body = "".join(turn.get("user", [])).strip()
        if body:
            t = make_turn(None, body)
            add_text(t, "".join(turn.get("gemini", [])).strip().removesuffix("---").rstrip())
            result.append(t)
    if result:
        match = re.search(r"^>\s*(?:导出时间|export(?:ed)? (?:date|on))\s*[:：]\s*(\d{4}-\d\d-\d\d)", text, re.M | re.I)
        digest = hashlib.sha256(text.encode()).hexdigest()
        count(audit, "untimed_export_turns", len(result))
        yield dict(client="gemini_export", session_id=digest, source_path=str(path), workspace_path="",
                   time_status="undated", exported_on=match[1] if match else None,
                   turns=result, tools_observed=False, text_observed=True)


def _desktop(path, audit):
    with read_database(path, audit) as db:
        tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
        if "ZCHATMESSAGESTOREDMODEL" not in tables:
            count(audit, "unsupported_format")
            return
        cols = {r[1] for r in db.execute("pragma table_info(ZCHATMESSAGESTOREDMODEL)")}
        if not {"ZCHATUUID","ZISUSERTURN","ZCREATEDTIME","ZMESSAGEUUID","ZMESSAGEINDEX"} <= cols:
            count(audit, "unsupported_format")
            return
        known = ({s for s, in db.execute("select distinct ZCHATUUID from ZCHATINFOSTOREDMODEL")}
                 if "ZCHATINFOSTOREDMODEL" in tables else set())
        groups, ids = {}, set()
        for sid, uid, is_user, seconds in db.execute(
                "select ZCHATUUID,ZMESSAGEUUID,ZISUSERTURN,ZCREATEDTIME from ZCHATMESSAGESTOREDMODEL "
                "order by ZCHATUUID,ZCREATEDTIME,ZMESSAGEINDEX,ZMESSAGEUUID"):
            if not isinstance(sid, str) or not sid or is_user != 1:
                continue
            if not isinstance(seconds, (float,int)):
                count(audit, "human_rows_without_time")
                continue
            if uid and (sid, uid) in ids:
                count(audit, "duplicate_human_ids")
                continue
            ids.add((sid, uid))
            try:
                ts = (CORE_DATA_EPOCH + timedelta(seconds=seconds)).isoformat()
            except (OverflowError, ValueError):
                count(audit, "human_rows_without_time")
                continue
            t = make_turn(ts, "")
            t.update(user_message_id=uid, text_observed=False)
            groups.setdefault(sid, []).append(t)
        count(audit, "desktop_index_only_sessions", len(known-groups.keys()))
        count(audit, "desktop_cached_human_turns", sum(map(len, groups.values())))
        for sid, turns in groups.items():
            yield dict(client="gemini_desktop", session_id=sid, turns=turns, workspace_path="",
                       started_at=turns[0]["timestamp"], ended_at=turns[-1]["timestamp"], source_path=str(path),
                       tools_observed=False, text_observed=False, usage_observed=False,
                       source_format="cached_message_roles_and_times", body_status="encrypted")


def _cli_parts(content):
    if isinstance(content, str):
        return content, 0, []
    elements = content if isinstance(content, list) else [content]
    text, files, images = [], [], 0
    for part in elements:
        if isinstance(part, str):
            text.append(part)
        elif isinstance(part, dict):
            if isinstance(part.get("text"), str) and not part.get("thought"):
                text.append(part["text"])
            media = part.get("fileData") or part.get("inlineData") or {}
            if isinstance(media, dict):
                images += str(media.get("mimeType", "")).startswith("image/")
                if isinstance(media.get("fileUri"), str):
                    files.append(media["fileUri"])
    return "\n".join(text), images, files


def _read_cli(path, audit):
    if path.suffix != ".jsonl":
        return json.loads(path.read_bytes())
    metadata, messages = {}, {}
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                count(audit, "malformed_rows")
                continue
            if not isinstance(row, dict):
                continue
            if is_cli_header(row):
                metadata.update(row)
            if isinstance(row.get("$set"), dict):
                update = dict(row["$set"])
                if isinstance(update.get("messages"), list):
                    messages = {m["id"]:m for m in update.pop("messages") if isinstance(m,dict) and "id" in m}
                metadata.update(update)
            elif "$rewindTo" in row:
                order = list(messages)
                index = order.index(row["$rewindTo"]) if row["$rewindTo"] in messages else 0
                for uid in order[index:]:
                    del messages[uid]
            elif "id" in row and "type" in row:
                messages[row["id"]] = row
            elif isinstance(row.get("$patch"), dict):
                patch = row["$patch"]
                for update in [patch, *patch.get("updates", [])]:
                    old = messages.get(update.get("id"))
                    if old:
                        if "content" in update:
                            old["content"] = update["content"]
                        calls = {c["id"]:c for c in old.get("toolCalls", []) if "id" in c}
                        for delta in update.get("toolCalls", []):
                            if delta.get("id") in calls and "result" in delta:
                                calls[delta["id"]]["result"] = delta["result"]
                for uid in patch.get("removeIds", []):
                    messages.pop(uid, None)
                if "orderIds" in patch:
                    messages = {uid:messages[uid] for uid in [*patch["orderIds"], *messages] if uid in messages}
    return dict(metadata, messages=list(messages.values()))


def _add_tokens(turn, record):
    if not isinstance(record, dict):
        return
    total = record.get("total")
    if type(total) is not int or total < 0:
        return
    inp, cached, out = (record.get(key) for key in ("input", "cached", "output"))
    thoughts, tool = record.get("thoughts", 0), record.get("tool", 0)
    previous = turn["usage"]
    if (all(type(x) is int and x >= 0 for x in (inp, cached, out, thoughts, tool))
            and inp >= cached and inp + out + thoughts + tool == total
            and (not previous["is_observed"] or previous["is_exact_split"])):
        add_usage(previous, usage(inp - cached + tool, cached, 0, out + thoughts))
    else:
        turn["usage"] = usage(None, None, None, None, previous["total_tokens"] + total, False)


def _cli(path, audit):
    header = _read_cli(path, audit)
    if not is_cli_header(header) or not isinstance(header.get("messages"), list):
        count(audit, "unsupported_format")
        return
    if header.get("kind") == "subagent":
        count(audit, "delegated_sessions")
        return
    turns, seen_calls, seen_messages = [], set(), set()
    current = None
    workspace = header.get("cwd") or ""
    for row in header["messages"]:
        if not isinstance(row, dict):
            continue
        ts, uid = utc(row.get("timestamp")), row.get("id")
        if not ts or (uid and uid in seen_messages):
            continue
        if uid:
            seen_messages.add(uid)
        typ = row.get("type")
        if typ == "user":
            body, images, files = _cli_parts(row.get("displayContent") or row.get("content"))
            if body.strip().startswith(("<session_context>", "<hook_context>")):
                count(audit, "injected_user_envelopes")
                continue
            if not (body.strip() or images or files):
                continue
            current = make_turn(ts, body)
            current.update(user_message_id=uid, image_count=images, attached_files=files)
            turns.append(current)
        elif typ == "gemini" and current is not None:
            current["model_name"] = row.get("model") or current.get("model_name")
            add_text(current, _cli_parts(row.get("content"))[0], ts, uid)
            touch(current, ts)
            _add_tokens(current, row.get("tokens"))
            for tool in row.get("toolCalls") or []:
                if not isinstance(tool, dict) or not tool.get("name"):
                    continue
                cid = tool.get("id")
                if cid in seen_calls and cid:
                    continue
                seen_calls.add(cid)
                step = make_step(tool["name"], tool.get("args") or {}, utc(tool.get("timestamp")) or ts,
                                 workspace, cid)
                status = str(tool.get("status") or "").lower()
                if status in {"success", "error"}:
                    finish_step(step, tool.get("result"), failed=status=="error")
                current["steps"].append(step)
                touch(current, step["timestamp"])
    if turns:
        for t in turns:
            close_turn(t)
        yield dict(client="gemini_cli", session_id=header["sessionId"], workspace_path=workspace,
                   source_path=str(path), started_at=turns[0]["timestamp"], ended_at=max(t["ended_at"] for t in turns),
                   turns=turns)


def read_discovered(path, audit):
    path = Path(path)
    audit.setdefault("claimed_paths", []).append(str(path))
    count(audit, "discovered_files")
    try:
        if path.suffix.lower() == ".md":
            yield from _export(path, audit)
        elif path.suffix.lower() in {".store",".sqlite",".sqlite3",".db"}:
            yield from _desktop(path, audit)
        else:
            yield from _cli(path, audit)
    except (OSError, ValueError, OverflowError, sqlite3.Error) as exc:
        audit.setdefault("read_errors", []).append({"path":str(path), "reason":type(exc).__name__})


def parse(home, audit):
    home = Path(home)
    paths = set((home/".gemini"/"tmp").glob("**/chats/session-*.json*"))
    paths.update((home/"Library/Caches/com.google.GeminiMacOS/Gemini").glob("*/ChatInfo*.store"))
    paths.update((home/"Library/Application Support/com.google.GeminiMacOS").glob("**/ChatInfo*.store"))
    audit["available"] = bool(paths) or (home/".gemini").is_dir()
    for path in sorted(paths):
        if path.is_file():
            yield from read_discovered(path, audit)
