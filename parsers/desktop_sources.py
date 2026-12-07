"""Local desktop chat storage: native event caches, SQLite transcripts and coverage."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import struct

from . import _browser_chats
from ._indexeddb import read_stores
from ._local_sqlite import read_database
from ._transcript import add_text, close_turn, parts, touch, utc
from .common import finish_step, make_step, make_turn


def _claim(audit, path):
    key = "claimed_paths" if path.is_file() else "protected_roots"
    audit.setdefault(key, []).append(str(path))


def _application(folder):
    # The storage origin survives relocation more often than the app's folder name.
    origin = folder.name.casefold()
    if origin.startswith("app_manus_"):
        return "manus"
    if origin.startswith("cue_desktop_"):
        return "cue"
    return "desktop_agent_cache"


def _attachments(event):
    paths, images = [], 0
    for item in event.get("attachments") or []:
        if not isinstance(item,dict):
            continue
        path = item.get("filePath") or item.get("path") or item.get("name")
        if isinstance(path,str) and path:
            paths.append(path)
        if str(item.get("mimeType") or item.get("type") or "").startswith("image"):
            images += 1
    return paths, images


def _tool(event, stamp, cwd):
    name = event.get("tool")
    if not isinstance(name,str) or not name:
        return None
    detail = event.get("detail") or {}
    if not isinstance(detail,dict):
        return None
    args = {}
    if isinstance(detail.get("textEditor"),dict):
        editor = detail["textEditor"]
        args = {"path":editor.get("path")}
        name = {"read":"Read","view":"Read","create":"Write","write":"Write","edit":"Edit"}.get(editor.get("action"), name)
    elif isinstance(detail.get("terminal"),dict):
        args = {"command":detail["terminal"].get("command")}
        name = "shell"
    elif isinstance(detail.get("webpageExtract"),dict):
        name, args = "webfetch", {"url":detail["webpageExtract"].get("url")}
    elif isinstance(detail.get("mcp"),dict) and isinstance(detail["mcp"].get("tool"),str):
        name = detail["mcp"]["tool"]
    step = make_step(name,args,stamp,cwd,event.get("actionId") or event.get("id"))
    state = event.get("status")
    if state in ("success","error","failed","rejected"):
        finish_step(step, event.get("result",event.get("output")), failed=state != "success")
        step["ended_at"] = stamp
    return step


def _task_clocks(events, session_id):
    """An opened task clock can explicitly name the human chat event that launched it."""
    starts, opens, deliveries = defaultdict(set), defaultdict(list), defaultdict(set)
    tasks_by_delivery = defaultdict(set)
    for event in events.values():
        if event.get("type") != "cascadeTaskClock":
            continue
        clock = event.get("clock")
        if not isinstance(clock, dict) or clock.get("sessionId") != session_id:
            continue
        task = clock.get("taskId")
        started = utc(clock.get("startedAt"))
        if not isinstance(task, str) or not task or task == session_id or not started:
            continue
        starts[task].add(started)
        if clock.get("phase") == "open":
            opens[task].append(str(event["id"]))
        delivery = clock.get("deliveryEventId")
        if clock.get("phase") == "delivered" and isinstance(delivery, str) and delivery:
            deliveries[task].add(delivery)
            tasks_by_delivery[delivery].add(task)
    clocks = {task: {"id":task, "basis":"task_clock_names_human_event", "clock_event_id":min(ids)}
              for task, ids in opens.items() if len(starts[task]) == 1}
    for task, boundary in clocks.items():
        if len(deliveries[task]) == 1:
            target, = deliveries[task]
            if len(tasks_by_delivery[target]) == 1:
                boundary["delivery_event_id"] = target
    return clocks


def _delivered_chat_parents(events, clocks):
    """Match both wrapper and original-message IDs, accepting only a one-to-one delivery."""
    named = defaultdict(set)
    for eid, event in events.items():
        named[eid].add(eid)
        alias = event.get("messageEventId")
        if event.get("type") == "chat" and isinstance(alias, str) and alias:
            named[alias].add(eid)
    by_reply = defaultdict(set)
    for task, clock in clocks.items():
        target = clock.get("delivery_event_id")
        if target and len(named[target]) == 1:
            eid, = named[target]
            event = events[eid]
            if event["type"] == "chat" and event.get("sender") == "assistant":
                by_reply[eid].add(task)
    return {eid:next(iter(tasks)) for eid,tasks in by_reply.items() if len(tasks) == 1}


def _locator(event):
    return {"path":event["_source_path"], "store":"events", "event_id":event["id"]}


def _turns(events, *, task_clocks=None):
    rows = sorted((v for v in events.values() if v["timestamp"]), key=lambda v:(v["timestamp"], str(v["id"])))
    turns, humans, actions = [], {}, {}
    loose_tools, loose_messages = [], []
    scoped = task_clocks is not None
    parents = _delivered_chat_parents(events, task_clocks) if scoped else {}
    workspace = ""
    for event in rows:
        if event["type"] != "chat" or event.get("sender") != "user":
            continue
        text = event.get("content")
        paths, images = _attachments(event)
        if not isinstance(text,str):
            text = ""
        if not text.strip() and not paths and not images:
            continue
        turn = make_turn(event["timestamp"],text)
        turn.update(user_message_id=event["id"], attached_files=paths, image_count=images)
        if scoped:
            turn.update(parent_status="unknown", tool_history_status="partial", source_locator=_locator(event))
        turns.append(turn)
        humans[event["id"]] = turn

    current = None
    for event in rows:
        stamp = event["timestamp"]
        kind, role = event["type"], event.get("sender")
        if kind == "chat" and role == "user" and event["id"] in humans:
            current = humans[event["id"]]
        elif kind == "deviceWorkspaceGitStatus":
            location = (event.get("workspaceGit") or {}).get("folderPath")
            if isinstance(location,str) and location.startswith("/"):
                workspace = location
        if kind == "chat" and role == "assistant":
            parent = parents.get(str(event["id"])) if scoped else None
            owner = humans.get(parent) if scoped else current
            body = event.get("content")
            if owner is not None and not (scoped and event.get("noRender") is True):
                add_text(owner,body,stamp,event["id"],parent)
                if scoped and isinstance(body,str) and body:
                    owner["messages"][-1].update(native_turn_id=parent, source_locator=_locator(event),
                        delivery_event_id=task_clocks[parent]["delivery_event_id"])
                touch(owner,stamp)
            elif scoped:
                msg = {"role":"assistant","id":event["id"],"timestamp":stamp,"text":body if isinstance(body,str) else "",
                       "source_locator":_locator(event),"ownership_status":"unassigned"}
                if event.get("noRender") is True:
                    msg["visibility"] = "not_user_visible"
                loose_messages.append(msg)
        elif kind == "toolUsed":
            if not scoped and current is None:
                continue
            step = _tool(event,stamp,workspace)
            if not step:
                continue
            if scoped:
                step["source_locator"] = _locator(event)
                if step["outcome"] != "unknown":
                    step["result_locator"] = _locator(event)
            key = step["call_id"]
            if key in actions:
                previous, owner = actions[key]
                if step["outcome"] != "unknown" or previous["outcome"] == "unknown":
                    started = previous["timestamp"]
                    if scoped:
                        step["source_locator"] = previous["source_locator"]
                    previous.update(step, timestamp=started)
                if owner is not None:
                    touch(owner,stamp)
            else:
                owner = None if scoped else current
                actions[key] = step,owner
                if owner is None:
                    loose_tools.append(step)
                else:
                    owner["steps"].append(step)
                    touch(owner,stamp)
    for t in turns:
        close_turn(t)
    return turns, workspace, loose_tools, loose_messages


def parse_indexed(folders, audit):
    """Decode explicitly selected Chromium IndexedDB folders as well as installed app caches.

    Only the sessions/events object stores are inspected. Role-bearing native chat events
    are required. IDB documents from different unrelated applications with other shapes
    cannot become chat turns. Related profiles can mirror the same session and events.
    """
    if isinstance(folders,(str,Path)):
        folders = [Path(folders)]
    info, groups = audit.setdefault("indexeddb",{}), defaultdict(dict)
    titles, origins, native_sizes = {}, defaultdict(set), defaultdict(Counter)
    seen_sources = defaultdict(set)
    mirrors = 0
    for folder in sorted(set(map(Path,folders))):
        loc = str(folder)
        sub = info[loc] = {}
        _claim(audit,folder)
        blobs = folder.with_suffix(".blob")
        if blobs.is_dir():
            _claim(audit,blobs)
        client = _application(folder)
        if _browser_chats.ORIGIN.fullmatch(folder.name) and "manus.im" not in folder.name:
            try:
                yield from _browser_chats.parse_folder(folder,sub)
            except (OSError,ValueError,IndexError,TypeError,struct.error) as exc:
                sub.update(status="unreadable_or_unsupported", reason=type(exc).__name__)
            continue
        if "manus.im" in folder.name:
            client = "manus"
        try:
            # Publish this store only if its complete LevelDB view is readable.
            records = list(read_stores(folder,{"events", "sessions"},sub))
        except (OSError, ValueError, IndexError, struct.error) as exc:
            sub.update(status="unreadable_or_unsupported", reason=type(exc).__name__)
            continue
        sub["status"] = "recognized_event_store" if records else "no_recognized_conversation_store"
        for store, row in records:
            if not isinstance(row,dict):
                continue
            if store == "sessions":
                sid = row.get("id")
                if isinstance(sid,str):
                    origins[sid].add(loc)
                    if isinstance(row.get("title"),str):
                        titles[sid] = row["title"]
                continue
            event, sid = row.get("payload"), row.get("sessionId")
            if not isinstance(sid,str) or not isinstance(event,dict) or not event.get("id") or not event.get("type"):
                sub["unrecognized_event_rows"] = sub.get("unrecognized_event_rows",0)+1
                continue
            if not utc(event.get("timestamp")):
                sub["events_without_timestamp"] = sub.get("events_without_timestamp",0)+1
            event = {**event, "timestamp":utc(event.get("timestamp")), "_source_path":loc}
            eid = str(event["id"])
            native_sizes[sid][client] += 1
            origins[sid].add(loc)
            seen_sources[sid,client].add(loc)
            if eid in groups[sid]:
                mirrors += 1
                old = groups[sid][eid]
                # Prefer terminal tool receipts and a later revision of the same event.
                def rank(item):
                    return item.get("status") in ("success","error","failed","rejected"), item["timestamp"] or "", len(item)
                if rank(event) <= rank(old):
                    continue
            groups[sid][eid] = event
    yielded = 0
    for sid, evidence in sorted(groups.items()):
        client = min(native_sizes[sid],key=lambda c:(-native_sizes[sid][c], c))
        requires_call_link = client in {"cue", "manus"}
        clocks = _task_clocks(evidence, sid) if requires_call_link else {}
        turns, workspace, loose_tools, loose_messages = _turns(
            evidence, task_clocks=clocks if requires_call_link else None)
        undated = []
        for v in evidence.values():
            if v["timestamp"] or v.get("type") != "chat" or v.get("sender") != "user":
                continue
            body = v.get("content") if isinstance(v.get("content"),str) else ""
            paths,images = _attachments(v)
            if body.strip() or paths or images:
                turn = make_turn(None,body)
                turn.update(user_message_id=v["id"], attached_files=paths, image_count=images)
                undated.append(turn)
        if not turns and not undated:
            continue
        source = min(seen_sources[sid,client])
        yielded += 1
        for group in (turns,undated):
            if group:
                for t in group:
                    clock = clocks.get(t["user_message_id"])
                    if clock:
                        t.update(native_turn_id=clock["id"], run_boundary=clock)
                    if requires_call_link:
                        t.setdefault("parent_status","unknown")
                loose = {}
                if requires_call_link and (group is turns or not turns):
                    loose = {"unassigned_steps":loose_tools, "unassigned_messages":loose_messages}
                yield dict(session_id=sid, client=client, workspace_path=workspace, **loose,
                           title=titles.get(sid), source_path=source, source_format="chromium_event_store",
                           # actionId identifies a call; planStepId can be reused by distinct tasks.
                           # Neither establishes membership of a call in the latest human's task.
                           **({"run_step_requires_native_id":True} if requires_call_link else {}),
                           started_at=group[0]["timestamp"], ended_at=max((t["ended_at"] for t in group if t.get("ended_at")),default=None),
                           time_status="dated" if group is turns else "undated", turns=group)
    audit.update(shared_native_events_removed=mirrors, indexed_cached_sessions=len(origins),
                 indexed_human_sessions=yielded, indexed_sessions_without_human_input=len(origins)-yielded)


def _tables(db):
    return {r[0] for r in db.execute("select name from sqlite_master where type='table'")}


def _content(value):
    if not isinstance(value,str):
        return "",0,[]
    if value.startswith(("[","{")):
        try:
            obj = json.loads(value)
        except ValueError:
            return value,0,[]
        if isinstance(obj,list):
            return parts(obj)
        if isinstance(obj,dict) and "content" in obj:
            return parts(obj["content"])
        if isinstance(obj,dict):
            return parts([obj])
    return value,0,[]


def _sql_sessions(rows, client, path, audit):
    sessions = defaultdict(list)
    for row in rows:
        if row["sid"] is None:
            continue
        sessions[str(row["sid"])].append(dict(row))
    for sid, records in sorted(sessions.items()):
        turns = []
        for r in records:
            ts = utc(r["ts"])
            text,images,attachments = _content(r["body"])
            if r["role"] in ("user","human") and (text.strip() or images or attachments):
                t = make_turn(ts,text)
                t.update(user_message_id=str(r["mid"]),image_count=images,attached_files=attachments)
                turns.append(t)
            elif turns and r["role"] in ("assistant","ai"):
                add_text(turns[-1],text,ts,str(r["mid"]))
                touch(turns[-1],ts)
        if not turns:
            continue
        r = records[0]
        for dated in (True, False):
            group = [t for t in turns if bool(t["timestamp"]) == dated]
            if group:
                if dated:
                    for t in group:
                        close_turn(t)
                yield dict(session_id=sid, client=client, workspace_path=r["workspace"] or "",
                           title=r["title"], source_path=str(path), source_format="native_sqlite",
                           started_at=min(t["timestamp"] for t in group) if dated else None,
                           ended_at=max(t["ended_at"] for t in group) if dated else None,
                           time_status="dated" if dated else "undated", turns=group)


def _native(path, kind, audit):
    report = audit.setdefault("sqlite_stores",{}).setdefault(str(path),{})
    _claim(audit,path)
    with read_database(path,report) as db:
        tables = _tables(db)
        rows = ()
        if kind == "cindy" and {"sessions","messages"} <= tables:
            report["session_headers"] = db.execute("select count(*) from sessions").fetchone()[0]
            report["message_rows"] = db.execute("select count(*) from messages").fetchone()[0]
            excludes = []
            for table in ("schedule_runs","orca_workers"):
                if table in tables:
                    excludes.append(f's.id not in (select session_id from {table} where session_id is not null)')
            clause = " where "+" and ".join(excludes) if excludes else ""
            rows = db.execute("""select m.id as mid, m.session_id as sid, m.content as body, m.role,
                       m.created_at as ts, s.title, s.working_dir as workspace from messages m
                       join sessions s on s.id=m.session_id""" + clause + " order by m.session_id,m.created_at,m.rowid")
        elif kind == "msty_studio" and {"conversationTexts","conversationTextChatSplits","conversationTextMessages"} <= tables:
            report["session_headers"] = db.execute("select count(*) from conversationTexts").fetchone()[0]
            report["message_rows"] = db.execute("select count(*) from conversationTextMessages").fetchone()[0]
            rows = db.execute("""select m.id as mid, m.chatSplitId as sid, m.content as body, m.role,
                       m.createdAt as ts, c.title, '' as workspace from conversationTextMessages m
                       join conversationTextChatSplits s on s.id=m.chatSplitId join conversationTexts c on c.id=s.conversationId
                       order by m.chatSplitId,m.createdAt,m.rowid""")
        elif kind == "kimi_desktop" and "conversations" in tables:
            report["session_headers"] = db.execute("select count(*) from conversations").fetchone()[0]
            report["status"] = "kernel_reference_index" if report["session_headers"] else "empty_conversation_store"
            return
        else:
            report["status"] = "schema_unrecognized"
            return
        report.update(status="readable_role_text", telemetry="role_text_only")
        yield from _sql_sessions(rows,kind,path,report)


def _manifest_only(path, kind, audit):
    report = audit.setdefault("other_local_stores",{})
    if kind == "floatboat":
        with path.open("rb") as file:
            sqlite = file.read(16)==b"SQLite format 3\0"
        status = "unrecognized_database" if sqlite else "encrypted_or_unknown_database"
    elif kind == "flowith":
        obj = json.loads(path.read_bytes())
        if not isinstance(obj,list):
            raise ValueError("unsupported task index")
        report[str(path)] = {"client":kind, "status":"task_index_no_speaker_provenance", "task_headers":len(obj),
                             "dated_headers":sum(isinstance(x,dict) and bool(utc(x.get("created_at"))) for x in obj)}
        return
    else:
        status = "unsupported_local_store"
    report[str(path)] = {"client":kind, "status":status}


def _vscode_record(data, client, source, audit):
    if not isinstance(data,dict) or not isinstance(data.get("requests"),list) or not data.get("sessionId"):
        return None
    turns = []
    for req in data["requests"]:
        if not isinstance(req,dict):
            continue
        msg = req.get("message")
        text = msg if isinstance(msg,str) else msg.get("text") if isinstance(msg,dict) else None
        if not isinstance(text,str) or not text.strip():
            continue
        ts = utc(req.get("timestamp"))
        turn = make_turn(ts,text)
        turn["user_message_id"] = req.get("requestId")
        response = req.get("response")
        if isinstance(response,str):
            add_text(turn,response)
        elif isinstance(response,list):
            for item in response:
                if isinstance(item,str):
                    add_text(turn,item)
                elif isinstance(item,dict) and item.get("kind") in (None,"markdownContent"):
                    if isinstance(item.get("value"),str):
                        add_text(turn,item["value"])
                    elif isinstance(item.get("content"),dict):
                        add_text(turn,item["content"].get("value"))
        turns.append(turn)
    if not turns:
        return None
    scope = data.get("workspaceFolder")
    return dict(client=client, session_id=str(data["sessionId"]), workspace_path=scope if isinstance(scope,str) else "",
                title=data.get("customTitle"), source_format="vscode_chat", source_path=str(source),
                started_at=turns[0]["timestamp"], ended_at=turns[-1]["timestamp"],
                time_status="dated" if all(t["timestamp"] for t in turns) else "undated", turns=turns)


def _vscode(root, client, audit):
    if not root.is_dir():
        return
    sub = audit.setdefault("editor_stores",{}).setdefault(str(root),{})
    candidates = {}
    workspaces = [root/"User/globalStorage", *sorted((root/"User/workspaceStorage").glob("*"))]
    for storage in workspaces:
        if not storage.is_dir():
            continue
        for file in sorted((storage/"chatSessions").glob("*")):
            if not file.is_file():
                continue
            _claim(audit,file)
            if file.suffix != ".json":
                sub["unsupported_transcript_files"] = sub.get("unsupported_transcript_files",0)+1
                continue
            try:
                row = json.loads(file.read_bytes())
                s = _vscode_record(row,client,file,sub)
                if s:
                    candidates[s["session_id"]] = s
            except (OSError,ValueError,TypeError):
                sub["unreadable_documents"] = sub.get("unreadable_documents",0)+1
        dbfile = storage/"state.vscdb"
        if not dbfile.is_file():
            continue
        sub["state_databases"] = sub.get("state_databases",0)+1
        try:
            with read_database(dbfile,sub) as db:
                if "ItemTable" not in _tables(db):
                    continue
                row = db.execute("select value from ItemTable where key='interactive.sessions'").fetchone()
                if row:
                    _claim(audit,dbfile)
                    obj = json.loads(row[0])
                    if isinstance(obj,list):
                        sub["legacy_session_records"] = sub.get("legacy_session_records",0)+len(obj)
                        for rec in obj:
                            s = _vscode_record(rec,client,dbfile,sub)
                            if s:
                                candidates.setdefault(s["session_id"],s)
                    else:
                        sub["unsupported_legacy_value"] = True
        except (OSError,sqlite3.DatabaseError,ValueError,TypeError):
            sub["unreadable_state_databases"] = sub.get("unreadable_state_databases",0)+1
    sub["human_sessions"] = len(candidates)
    yield from candidates.values()


def parse(home, audit):
    folders = list(_browser_chats.browser_folders(home))
    for app_root in (home/"Library/Application Support", home/".config", home/"AppData/Roaming"):
        for editor in ("Code","Code - Insiders","VSCodium"):
            yield from _vscode(app_root/editor,editor.lower().replace(" ","_"),audit)
        for client in ("Manus","Cue","kimi-desktop"):
            root = app_root/client
            if root.is_dir():
                _claim(audit,root)
                folders.extend(sorted((root/"IndexedDB").glob("*.indexeddb.leveldb")))
        for app, kind, pattern in (("Cindy","cindy","cindy-*.db"),
                                   ("MstyStudio","msty_studio","File System/*/t/*/*"),
                                   ("kimi-desktop","kimi_desktop","daimon-share/daimon/agents/*/sessions/hosted-logical/conversations.sqlite"),
                                   ("floatboat","floatboat",".floatboat/app.db"),
                                   ("flowith-os-beta","flowith","data/agent-data/tasks/index.meta.json")):
            base = app_root/app
            for path in sorted(base.glob(pattern)):
                if not path.is_file() or (kind=="msty_studio" and not path.name.isdecimal()):
                    continue
                try:
                    if kind=="msty_studio":
                        with path.open("rb") as f:
                            if f.read(16)!=b"SQLite format 3\0":
                                continue
                    if kind in ("floatboat","flowith"):
                        _claim(audit,path)
                        _manifest_only(path,kind,audit)
                    else:
                        yield from _native(path,kind,audit)
                except (OSError,sqlite3.DatabaseError,ValueError) as exc:
                    audit.setdefault("read_errors",{})[str(path)] = type(exc).__name__
            if base.is_dir() and app != "Cindy":
                _claim(audit,base)
    # ChatGPT desktop can persist encrypted conversations. Inventory only the actual
    # conversation directories; browser cookies or a CUA service install are not evidence.
    for root in (home/"Library/Application Support/com.openai.chat",home/"Library/Containers/com.openai.chat/Data/Library/Application Support/com.openai.chat"):
        if root.is_dir():
            for directory in sorted(root.glob("conversations*")):
                if directory.is_dir():
                    audit.setdefault("other_local_stores",{})[str(directory)] = {
                        "client":"chatgpt_desktop","status":"native_store_decoder_unavailable",
                        "files":sum(p.is_file() for p in directory.rglob("*"))}
    yield from parse_indexed(folders,audit)
    for key in ("claimed_paths","protected_roots"):
        audit[key] = sorted(set(audit.get(key,[])))
