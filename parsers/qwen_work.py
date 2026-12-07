"""QwenWork CN desktop UI, Flash engine DB and legacy project transcripts."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sqlite3
from datetime import datetime

from . import _opencode, _qwen_work_collaboration, claude_code
from ._journal import add_counts
from ._local_sqlite import read_database
from ._transcript import add_text, close_turn, count, parts, touch, utc
from .common import finish_step, make_step, make_turn, usage

FLASH_PATH = Path(".harness/flash-cli/qwenwork/qwenwork.db")
HOST_DIRS = {".qwenworkcn", "qwenworkcn"}


def _json(value, default):
    try:
        return json.loads(value) if isinstance(value, str) else default
    except ValueError:
        return default


def _columns(db, name):
    # Only these native, known table names are passed in. Do not query a view.
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone():
        return set()
    return {r[1] for r in db.execute(f'PRAGMA table_info("{name}")')}


def _background(data):
    return (any(data.get(k) in (True, 1) for k in ("isSidechain", "isScheduledTask", "is_scheduled_task"))
            or bool(data.get("parentSessionId") or data.get("scheduledTaskId") or data.get("scheduled_task_id"))
            or any(data.get(k) in ("cron", "scheduled", "automation", "subagent")
                   for k in ("source", "created_source", "trigger")))


def _read_flash(path, audit):
    with read_database(path, audit) as db:
        cols = {k: _columns(db,k) for k in ("session","message","part")}
        if not _opencode.matches(cols) or "time_created" not in cols["message"]:
            count(audit, "unknown_flash_schema")
            return [], set()
        children = {r[0] for r in db.execute("SELECT id FROM session WHERE parent_id IS NOT NULL AND parent_id != ''")}
        return list(_opencode.sessions(db,path,audit,client="qwen_work")), children


def _tool(block, stamp, workspace, calls, current):
    kind = block.get("type", "")
    if not isinstance(kind,str) or not kind.startswith("tool-") or kind == "tool-Thinking":
        return
    cid = block.get("toolCallId") or block.get("tool_call_id")
    if not isinstance(cid,str) or not cid:
        return
    state = block.get("state")
    result = block.get("output", block.get("result"))
    if state in {"input-streaming", "approval-requested", "output-denied"}:
        return
    if result is None and state not in {"output-available", "output-error"}:
        return  # Merely rendering a proposal is not evidence a tool ran.
    if cid not in calls:
        name = block.get("toolName") or block.get("tool_name") or kind[5:]
        step = make_step(name, block.get("input") or {}, None, workspace, cid)
        current["steps"].append(step)
        calls[cid] = step
    step = calls[cid]
    failed = state == "output-error" or isinstance(result,dict) and (
        result.get("isError") is True or result.get("ok") is False)
    confirmed = failed or state == "output-available" or isinstance(result,dict) and result.get("ok") is True
    if confirmed:
        finish_step(step, result, failed=failed)
        step["ended_at"] = stamp


def _read_desktop(path, audit):
    """Read host messages in their native sub-chat sequence; never join replies across sub-chats."""
    with read_database(path, audit) as db:
        sc, mc = _columns(db,"sub_chats"), _columns(db,"messages")
        if not {"id","session_id"} <= sc or not {"id","role","parts","updated_at","sequence","sub_chat_id"} <= mc:
            count(audit,"unknown_desktop_schema")
            return []
        source_fields = {"id","isScheduledTask","is_scheduled_task","scheduledTaskId","scheduled_task_id",
                         "source","created_source","trigger"}
        columns = _columns(db, "sessions") & source_fields
        machine_hosts = set()
        if "id" in columns and len(columns)>1:
            selection = ", ".join('"'+col+'"' for col in sorted(columns))
            machine_hosts = {row["id"] for row in db.execute("SELECT "+selection+" FROM sessions")
                             if _background(dict(row))}
        chats = []
        for sub in db.execute("SELECT * FROM sub_chats ORDER BY session_id,id"):
            sid, sub_id = sub["session_id"], sub["id"]
            if not isinstance(sid,str) or not sid:
                count(audit,"subchat_without_session_id")
                continue
            ext = _json(sub["ext"], {}) if "ext" in sc else {}
            ext = ext if isinstance(ext,dict) else {}
            binding = ext.get("engineSessionBindingV1") or {}
            if not (isinstance(binding,dict) and binding.get("hostSessionId") == sid
                    and binding.get("subChatId") == sub_id and binding.get("engineId") == "opencode"):
                binding = {}
            background = sid in machine_hosts or _background(dict(sub)) or _background(ext)
            turns, calls, current = [], {}, None
            if not background:
                for row in db.execute("SELECT * FROM messages WHERE sub_chat_id=? ORDER BY sequence,id",(sub_id,)):
                    blocks = _json(row["parts"], [])
                    if not isinstance(blocks,list):
                        continue
                    stamp = utc(row["created_at"]) if "created_at" in mc else None
                    last = utc(row["updated_at"])
                    if row["role"] == "user":
                        current = None
                        if _background(dict(row)):
                            continue
                        user_parts = [b for b in blocks if isinstance(b,dict) and not (b.get("synthetic") or b.get("ignored"))]
                        for b in user_parts:
                            if b.get("type") == "text" and "text" not in b and isinstance(b.get("content"),str):
                                b["text"] = b["content"]
                        text, images, files = parts(user_parts)
                        if not text.strip() and not images and not files:
                            continue
                        current = make_turn(stamp,text)
                        current.update(user_message_id=row["id"],image_count=images,attached_files=files)
                        if last:
                            current["host_updated_at"] = last
                        turns.append(current)
                    elif row["role"] == "assistant" and current is not None:
                        for b in blocks:
                            if isinstance(b,dict):
                                if b.get("type") == "text":
                                    add_text(current,b.get("text") or b.get("content"),last,row["id"])
                                _tool(b,last,None,calls,current)
                        if current["timestamp"]:
                            touch(current,last)
            else:
                count(audit,"desktop_background_subchats")
            chats.append((sid, sub_id, binding, turns, background))
        return chats


def _same_prompt(left, right):
    return (left["user_text"],left["attached_files"],left["image_count"]) == (
        right["user_text"],right["attached_files"],right["image_count"])


def _overlay(engine, displayed, audit):
    """The persisted engine binding identifies both ends. Keep distinct human continuations."""
    native = engine["turns"]
    same_sequence = len(native)==len(displayed) and all(_same_prompt(a,b) for a,b in zip(native,displayed))
    used = set()
    for index, ui in enumerate(displayed):
        matches = [i for i,t in enumerate(native) if i not in used and _same_prompt(t,ui)]
        verified = []
        for i in matches:
            candidate = native[i]
            if candidate.get("user_message_id") and candidate["user_message_id"] == ui.get("user_message_id"):
                verified.append(i)
                continue
            a, b = candidate.get("assistant_text"), ui.get("assistant_text")
            if a and b and a != b:
                continue
            left = candidate.get("timestamp")
            right = ui.get("timestamp") or ui.get("host_updated_at")
            if left and right:
                if abs((datetime.fromisoformat(left)-datetime.fromisoformat(right)).total_seconds()) <= 5:
                    verified.append(i)
            elif a and a == b and len(a) >= 24 and same_sequence and i == index:
                verified.append(i)
        pos = verified[0] if len(verified)==1 else None
        if pos is None:
            engine["tools_observed"] = False
            native.append(ui)
            used.add(len(native)-1)
            continue
        used.add(pos)
        t = native[pos]
        count(audit,"mirrored_host_inputs")
        t["host_user_message_id"] = ui.get("user_message_id")
        if not t.get("assistant_text"):
            t["assistant_text"] = ui.get("assistant_text","")
        steps = {s.get("call_id"):s for s in t["steps"] if s.get("call_id")}
        for step in ui["steps"]:
            old = steps.get(step["call_id"])
            if old is None:
                t["steps"].append(step)
            elif old["outcome"] == "unknown" and step["outcome"] != "unknown":
                old.update({k:step[k] for k in ("outcome","is_error","ended_at")})


def _emit_native(flash, desktop, audit):
    engine, children = ([], set())
    if flash and flash.is_file():
        try:
            engine, children = _read_flash(flash,audit)
        except (sqlite3.Error,OSError) as exc:
            audit.setdefault("unreadable",[]).append({"path":str(flash),"reason":type(exc).__name__})
    native = {s["session_id"]:s for s in engine}
    groups = defaultdict(list)
    for ui in desktop:
        try:
            chats = _read_desktop(ui,audit)
        except (sqlite3.Error,OSError) as exc:
            audit.setdefault("unreadable",[]).append({"path":str(ui),"reason":type(exc).__name__})
            continue
        for sid, sub_id, binding, turns, background in chats:
            linked = binding.get("nativeSessionId")
            namespace = binding.get("storageNamespace")
            exact_store = flash and isinstance(namespace,str) and os.path.normpath(namespace)==str(flash)
            # A backup can move. To use a relocated namespace require the expected
            # store layout AND independently matching display text inside the linked ID.
            relocated = (flash and isinstance(namespace,str) and
                         namespace.replace("\\","/").endswith("/.qwenworkcn/"+FLASH_PATH.as_posix())
                         and any(_same_prompt(a,b) for a in turns for b in native.get(linked,{}).get("turns",[])))
            if not (exact_store or relocated):
                linked = None
            if background or linked in children:
                native.pop(linked,None)
                continue
            base = native.pop(linked,None)
            if base:
                _overlay(base,turns,audit)
                count(audit,"bound_engine_subchats")
                base["engine_session_id"] = linked
            else:
                base = dict(client="qwen_work",workspace_path="",tools_observed=False,source_path=str(ui),turns=turns)
            groups[sid].append(base)
    for sid, records in groups.items():
        turns, seen = [], set()
        for record in records:
            for turn in record["turns"]:
                uid = turn.get("host_user_message_id") or turn.get("user_message_id")
                key = (uid, turn["user_text"], turn["image_count"], tuple(turn["attached_files"]))
                if uid and key in seen:
                    count(audit, "mirrored_host_inputs")
                    continue
                seen.add(key)
                turns.append(turn)
        for dated in (True,False):
            group = [t for t in turns if bool(t.get("timestamp")) == dated]
            if not group:
                continue
            if dated:
                group.sort(key=lambda t:t["timestamp"])
                for t in group:
                    close_turn(t)
            base = dict(records[0])
            base.pop("unallocated_usage", None)
            if dated and len(group) == len(turns):
                remainder = dict(usage(), is_observed=False)
                for record in records:
                    if record.get("unallocated_usage"):
                        add_counts(remainder, record["unallocated_usage"])
                if remainder["is_observed"]:
                    base["unallocated_usage"] = remainder
            base.update(session_id=sid,turns=group,time_status="dated" if dated else "undated",
                        tools_observed=all(r.get("tools_observed",True) for r in records),
                        started_at=group[0]["timestamp"],ended_at=max((t.get("ended_at") or t["timestamp"] for t in group)) if dated else None)
            yield base
    yield from native.values()


def _legacy(path, audit, spawned, ids):
    if "subagents" in path.parts or path.name.startswith("agent-"):
        count(audit,"legacy_child_files")
        return None
    s = claude_code._parse_file(path,audit,spawned,ids)
    if s:
        s["client"] = "qwen_work"
        s["source_format"] = "qwen_work_legacy_jsonl"
    return s


def matches_discovered(path, head):
    own_root = any(part.lower() in HOST_DIRS for part in path.parts)
    if head.startswith(b"SQLite format 3\x00"):
        return path.name == "qwenwork.db" or (own_root and path.name == "agents.db")
    if path.name == "state.json" and own_root and "collaboration" in path.parts:
        return head.lstrip().startswith(b"{") and b'"accounts"' in head
    return own_root and "projects" in path.parts and path.suffix == ".jsonl"


def read_discovered(path,audit):
    if path.name == "state.json":
        yield from _qwen_work_collaboration.sessions(path, audit)
    elif path.suffix==".db":
        yield from _emit_native(path if path.name=="qwenwork.db" else None,[path] if path.name=="agents.db" else [],audit)
    else:
        record = _legacy(path,audit,{},set())
        if record:
            yield record


def _desktop_dirs(home):
    return [base/"QwenWorkCN" for base in (home/"Library/Application Support",home/".config",
                                             home/"AppData/Roaming",home/"AppData/Local")]


def _layout(root, app, audit):
    roots = ([root] if root else []) + list(app)
    protected = audit.setdefault("protected_roots", [])
    protected.extend(str(p) for p in roots if p.is_dir() and str(p) not in protected)
    audit["available"] = bool(protected)
    seen = set(audit.setdefault("claimed_paths", []))
    flash = root/FLASH_PATH if root is not None else None
    if flash is None or not flash.is_file() or str(flash) in seen:
        flash = None
    desktop = [p for base in app if (p:=base/"data/agents.db").is_file() and str(p) not in seen]
    files = sorted(p for p in (root/"projects").rglob("*.jsonl") if str(p) not in seen) if root else []
    collab = sorted({p for base in app for pattern in ("*/*/state.json", "*/*/channel-v1/state.json")
                     for p in (base/"data/collaboration").glob(pattern) if p.is_file() and str(p) not in seen})
    audit["claimed_paths"].extend(str(p) for p in [flash,*desktop,*files,*collab] if p)
    for name, number in (("flash_databases", int(flash is not None)), ("desktop_databases", len(desktop)),
                         ("legacy_files",len(files)), ("collaboration_snapshots",len(collab))):
        count(audit,name,number)
    yield from _emit_native(flash,desktop,audit)
    spawned, ids = {}, set()
    records = [s for p in files if (s:=_legacy(p,audit,spawned,ids))]
    for s in records:
        turns = s["turns"]
        digest = claude_code._fingerprint(turns[0]["user_text"])
        if digest in spawned and spawned[digest]<=turns[0]["timestamp"]:
            count(audit,"legacy_agent_seeded_turns")
            turns.pop(0)
        if turns:
            s.update(started_at=turns[0]["timestamp"],ended_at=max(t["ended_at"] for t in turns))
            yield s
    for path in collab:
        yield from _qwen_work_collaboration.sessions(path, audit)


def parse(home,audit):
    app = _desktop_dirs(home)
    if home == Path.home() and os.environ.get("XDG_CONFIG_HOME"):
        extra = Path(os.environ["XDG_CONFIG_HOME"])/"QwenWorkCN"
        if extra.is_absolute() and extra not in app:
            app.append(extra)
    yield from _layout(home/".qwenworkcn",app,audit)


def parse_additional(directories, audit):
    # A whole exported home needs the same multi-store binding as a live home.
    # Read only paths inside explicitly selected directories; never follow a path
    # taken from metadata to locate another database.
    for directory in sorted(directories):
        if not directory.is_dir():
            continue
        if (directory/".qwenworkcn").is_dir():
            yield from _layout(directory/".qwenworkcn", _desktop_dirs(directory)+[directory/"QwenWorkCN"], audit)
        elif directory.name.lower()==".qwenworkcn":
            yield from _layout(directory, [], audit)
        elif directory.name.lower()=="qwenworkcn":
            yield from _layout(None, [directory], audit)
