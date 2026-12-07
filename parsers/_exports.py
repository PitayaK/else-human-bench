"""Structural offline ingress for role-tagged conversations, independent of the host name."""
import hashlib
import json
import re
from datetime import datetime
from collections import defaultdict

from pipeline.redaction import redact_text
from ._transcript import add_text, count, parts, touch, utc
from .common import finish_step, make_step, make_turn, visible_payload

ROLES = {"user", "human", "assistant", "ai", "model", "tool", "function", "system", "developer"}


def _timestamp(message):
    for key in ("timestamp", "created_at", "create_time", "createdAt", "time", "date"):
        value = message.get(key)
        if isinstance(value, dict):
            value = value.get("created")
        result = utc(value)
        if result:
            return result
    return None


def _body(content):
    if isinstance(content, dict) and isinstance(content.get("parts"), list):
        blocks = []
        for part in content["parts"]:
            if isinstance(part, str):
                blocks.append({"type": "text", "text": part})
            elif isinstance(part, dict):
                if part.get("content_type") == "image_asset_pointer":
                    blocks.append({"type": "image"})
                else:
                    blocks.append(part)
        content = blocks
    return parts(content)


def _sid(obj, messages):
    for key in ("conversation_id", "session_id", "sessionId", "id", "uuid"):
        if isinstance(obj.get(key), (str, int)) and obj[key]:
            return str(obj[key])
    # Relocated copies without native IDs retain the same identity.
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _role(message):
    role = message.get("role") or message.get("author") or message.get("type")
    if isinstance(role, dict):
        role = role.get("role")
    return role.lower() if isinstance(role, str) else ""


def _tool_step(call, msg, when, cwd, fallback):
    if not isinstance(call,dict):
        return None
    descriptor = call.get("function") or call
    if not isinstance(descriptor, dict) or not descriptor.get("name"):
        return None
    step = make_step(descriptor["name"], descriptor.get("arguments", {}), when or fallback,
                     cwd, call.get("id"))
    step.update(start_observed=bool(when), parent_message_id=msg.get("id"))
    return step


def _return(step, msg, when):
    content = msg.get("content",msg.get("text",""))
    if content is not None:
        step["result"] = visible_payload(content)
    if "is_error" in msg or msg.get("status") in {"completed","success","error","failed"}:
        failed = msg.get("is_error") or msg.get("status") in {"error","failed"}
        finish_step(step,content,failed=bool(failed))
    step["ended_at"] = when


def _bind_work(record, msg, session_id):
    if msg.get("_run_conflict"):
        record["run_boundary_conflict"] = True
        return
    work = msg.get("_working_turn")
    if not work:
        return
    if record.get("native_turn_id") not in (None,work):
        record["run_boundary_conflict"] = True
        return
    if record.get("native_turn_id") == work:
        record["run_boundary"]["receipt_id"] = msg.get("id")
        return
    record.update(native_turn_id=work, native_run_source_session_id=session_id,
                  run_boundary={"id":work, "basis":"chatgpt_working_turn_id", "message_id":msg.get("id")})


def _exchange(obj, messages, path, audit, client, *, tools_observed=False, chatgpt_native=False):
    if not isinstance(messages, list) or not messages:
        return
    turns, calls = [], {}
    current = None
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = _role(msg)
        meta = msg.get("metadata")
        if isinstance(meta, dict) and (meta.get("is_visually_hidden_from_conversation") or meta.get("is_system_message")):
            if role in ("user", "human"):
                current = None
            continue
        content = msg.get("content", msg.get("text", ""))
        text, images, files = _body(content)
        when = _timestamp(msg)
        if role in ("user", "human"):
            if not text.strip() and not images and not files:
                current = None
                continue
            current = make_turn(when, text)
            current.update(image_count=images, attached_files=files, user_message_id=msg.get("id") or msg.get("uuid"))
            if "_parent_id" in msg:
                current["parent_message_id"] = msg["_parent_id"]
                current["parent_status"] = msg.get("_parent_status") if chatgpt_native else (
                    "native_parent" if msg["_parent_id"] else "unknown")
            if chatgpt_native:
                _bind_work(current,msg,obj.get("conversation_id") or obj.get("id"))
            turns.append(current)
        elif current is not None and role in ("assistant", "ai", "model"):
            if not isinstance(content,dict) or content.get("content_type") not in {"thoughts","reasoning_recap"}:
                add_text(current, text, when, msg.get("id") or msg.get("uuid"), msg.get("_parent_id"))
                if not text and msg.get("id"):
                    current.setdefault("messages", []).append(dict(role="assistant",id=msg["id"],
                        parent_id=msg.get("_parent_id"),text="",timestamp=when,visibility="metadata"))
            current["model_name"] = msg.get("model") or (meta.get("model_slug") if isinstance(meta,dict) else None) or current["model_name"]
            if current["timestamp"]:
                touch(current, when)
            for call in msg.get("tool_calls") or []:
                step = _tool_step(call,msg,when,obj.get("workspace_path"),current["timestamp"])
                if step is None:
                    continue
                if chatgpt_native:
                    _bind_work(step,msg,obj.get("conversation_id") or obj.get("id"))
                current["steps"].append(step)
                if call.get("id"):
                    calls[call["id"]] = (step,current)
        elif role in ("tool","function") and msg.get("tool_call_id") in calls:
            step, owner = calls[msg["tool_call_id"]]
            _return(step,msg,when)
            if chatgpt_native:
                _bind_work(step,msg,obj.get("conversation_id") or obj.get("id"))
            if owner["timestamp"]:
                touch(owner,when)
    if not turns:
        return
    for turn in turns:
        if turn["timestamp"] and turn.get("ended_at") and turn["ended_at"] >= turn["timestamp"]:
            turn["duration_sec"] = (datetime.fromisoformat(turn["ended_at"])-datetime.fromisoformat(turn["timestamp"])).total_seconds()
        turn.setdefault("ended_at",turn["timestamp"])
    sid = _sid(obj, messages)
    source = obj if "mapping" in obj or "messages" in obj else {"container":obj,"messages":messages}
    digest = hashlib.sha256(json.dumps(source,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    base = dict(client=client,session_id=sid,title=obj.get("title"),source_path=str(path), source_sha256=digest,
                workspace_path=obj.get("workspace_path"),tools_observed=tools_observed)
    # A partial timestamp cannot be filled from a file mtime or an adjacent handoff.
    for dated in (True,False):
        group = [t for t in turns if bool(t["timestamp"]) == dated]
        if group:
            yield dict(**base, turns=group, time_status="observed" if dated else "undated",
                       started_at=min(t["timestamp"] for t in group) if dated else None,
                       ended_at=max((t["ended_at"] or t["timestamp"]) for t in group) if dated else None)


def chatgpt_sessions(obj,path,audit):
    """Use each native human node once, attaching assistant nodes via their actual parent."""
    if not isinstance(obj,dict) or not isinstance(obj.get("mapping"),dict):
        return
    mapping = obj["mapping"]
    sid = obj.get("conversation_id") or obj.get("id")
    exchanges = defaultdict(set)
    for node in mapping.values():
        msg = (node.get("message") or {}) if isinstance(node,dict) else {}
        metadata = msg.get("metadata") or {}
        work, exchange = metadata.get("working_turn_id"), metadata.get("turn_exchange_id")
        if isinstance(work,str) and work and isinstance(exchange,str) and exchange:
            exchanges[work].add(exchange)
    def visible_parent(node):
        seen = set()
        parent = node.get("parent")
        while isinstance(parent,str) and parent not in seen and isinstance(mapping.get(parent),dict):
            seen.add(parent)
            node = mapping[parent]
            message = node.get("message") or {}
            meta = message.get("metadata") or {}
            if _role(message) in {"user","assistant"} and not (meta.get("is_visually_hidden_from_conversation")
                    or meta.get("is_system_message")):
                return message.get("id") or parent, "native_parent"
            parent = node.get("parent")
        if parent is None and "parent" in node and not node.get("_missing_parent"):
            return None, "root"
        return None, "unknown"
    grouped = defaultdict(list)
    detached, receipts = {}, defaultdict(list)
    humans = []
    for key,node in mapping.items():
        if not isinstance(node,dict) or not isinstance(node.get("message"),dict):
            continue
        msg = dict(node["message"])
        msg.pop("_working_turn", None)
        msg.pop("_run_conflict", None)
        msg.setdefault("id", key)
        msg["_parent_id"], msg["_parent_status"] = visible_parent(node)
        meta = msg.get("metadata") or {}
        work = meta.get("working_turn_id")
        if isinstance(work,str) and work:
            msg["_working_turn"] = work
            msg["_run_conflict"] = bool(node.get("_run_conflict") or len(exchanges[work]) > 1)
        recipient = msg.get("recipient")
        if (_role(msg) == "assistant" and isinstance(recipient,str)
                and recipient not in {"", "all", "user", "assistant"}):
            content = msg.get("content") or {}
            argument = content.get("text") if isinstance(content,dict) else content
            msg["tool_calls"] = [*(msg.get("tool_calls") or []),
                                 {"id":key,"function":{"name":recipient,"arguments":argument or {}}}]
            msg["content"] = ""
        elif _role(msg) in ("tool","function"):
            msg.setdefault("tool_call_id",node.get("parent"))
            # A completed message transport is not a tool exit code. Keep status
            # unknown unless this tool result explicitly reports a failure/success.
            if msg.get("status") in {"finished_successfully","in_progress"}:
                msg.pop("status")
            if isinstance(node.get("parent"),str):
                receipts[node["parent"]].append(msg)
        if _role(msg) == "user":
            humans.append((key,msg))
        elif _role(msg) in ("assistant","tool","function"):
            parent = node.get("parent")
            seen = set()
            same_work = True
            while isinstance(parent,str) and parent not in seen and isinstance(mapping.get(parent),dict):
                seen.add(parent)
                ancestor = mapping[parent]
                prior_msg = ancestor.get("message") or {}
                prior_work = (prior_msg.get("metadata") or {}).get("working_turn_id")
                if prior_work and work and prior_work != work:
                    same_work = False
                if _role(prior_msg) == "user":
                    grouped[parent].append(msg)
                    break
                parent = ancestor.get("parent")
            else:
                # Missing intermediate pages do not erase the call. The run can
                # still be proved by a visible declaration and its native tool reply.
                if (_role(msg) == "assistant" and msg.get("tool_calls") and same_work and work
                        and (parent is None or isinstance(parent,str) and parent not in seen) and not msg.get("_run_conflict")
                        and not meta.get("is_visually_hidden_from_conversation") and not meta.get("is_system_message")):
                    detached[key] = msg
    ordered = []
    for key,msg in sorted(humans,key=lambda x:(_timestamp(x[1]) or "",x[0])):
        ordered.append(msg)
        ordered.extend(sorted(grouped[key],key=lambda m:(_timestamp(m) or "",str(m.get("id") or ""))))
    for session in _exchange(obj,ordered,path,audit,"chatgpt",chatgpt_native=True):
        session["source_format"] = "chatgpt_mapping"
        session["run_step_requires_native_id"] = True
        human_runs = {t["native_turn_id"] for t in session["turns"] if t.get("native_turn_id") and not t.get("run_boundary_conflict")}
        known = {s.get("call_id") for t in session["turns"] for s in t["steps"]}
        for key,msg in detached.items():
            work = msg["_working_turn"]
            if work not in human_runs or key in known:
                continue
            linked = receipts[key]
            if (len(linked) != 1 or linked[0].get("_working_turn") != work or linked[0].get("_run_conflict")
                    or linked[0].get("tool_call_id") != key):
                count(audit,"chatgpt_detached_calls_without_unique_receipt")
                continue
            declaration = next((c for c in msg["tool_calls"] if c.get("id") == key),None)
            start, end = _timestamp(msg), _timestamp(linked[0])
            if declaration is None or not start or not end or end < start:
                continue
            step = _tool_step(declaration,msg,start,obj.get("workspace_path"),None)
            if step is None:
                continue
            _bind_work(step,msg,sid)
            _return(step,linked[0],end)
            step["run_boundary"]["receipt_id"] = linked[0].get("id")
            step["run_boundary"]["basis"] = "chatgpt_working_turn_and_direct_tool_receipt"
            session.setdefault("unassigned_steps",[]).append(step)
            known.add(key)
            count(audit,"chatgpt_detached_calls_verified_by_run_and_receipt")
        yield session


def exports(obj,path,audit):
    if isinstance(obj,dict) and "mapping" in obj:
        yield from chatgpt_sessions(obj,path,audit)
        return
    if isinstance(obj,dict) and isinstance(obj.get("conversations"),list):
        obj = obj["conversations"]
    if isinstance(obj,list) and obj and all(isinstance(m,dict) and _role(m) in ROLES for m in obj):
        obj = {"messages":obj}
    for item in obj if isinstance(obj,list) else [obj]:
        if not isinstance(item,dict):
            continue
        if "mapping" in item:
            yield from chatgpt_sessions(item,path,audit)
            continue
        messages = item.get("messages")
        if not isinstance(messages,list):
            continue
        via = item.get("client") or item.get("harness")
        client = "local_export"
        if isinstance(via,str) and via.strip():
            client = redact_text(via.strip())[:80] if len(via.strip()) > 80 else via.strip()
        yield from _exchange(item,messages,path,audit,client)


def jsonl_groups(rows,path,audit):
    groups = defaultdict(list)
    for row in rows:
        if isinstance(row.get("messages"), list) or isinstance(row.get("mapping"), dict):
            yield from exports(row, path, audit)
            continue
        payload = row.get("message",row)
        if not isinstance(payload,dict) or _role(payload) not in ROLES:
            continue
        sid = row.get("session_id") or row.get("sessionId") or row.get("conversation_id")
        if not isinstance(sid,(str,int)) and sid is not None:
            continue
        if payload is not row:
            payload = {**row,**payload}
        groups[(sid, row.get("client") if isinstance(row.get("client"),str) else None)].append(payload)
    for (sid,client),messages in groups.items():
        yield from _exchange({"session_id":sid}, messages, path, audit, client or "local_export")

_ROLE_HEADING = re.compile(r"^#{1,6}\s+(user|human|用户|人类|assistant|AI|助手)(?:\s*[|·]\s*(.+?))?\s*$", re.I)


def markdown_export(path, audit):
    """Role headings are evidence in a transcript export; prose and fenced examples are not."""
    messages = []
    role = timestamp = None
    body = []
    fence = None
    def flush():
        if role is not None:
            messages.append(dict(role=role, timestamp=timestamp, content="".join(body).strip()))
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            stripped = line.strip()
            delimit = re.match(r"^(`{3,}|~{3,})",stripped)
            if delimit:
                marker=delimit[1]
                if fence is None:
                    fence=marker
                elif stripped.startswith(fence) and not stripped.strip(fence[0]):
                    fence=None
            match = _ROLE_HEADING.fullmatch(stripped) if not fence else None
            if match:
                flush()
                role = "user" if match[1].lower() in {"user","human","用户","人类"} else "assistant"
                timestamp = match[2]
                body = []
            elif role:
                body.append(line)
        flush()
    if {m["role"] for m in messages} == {"user","assistant"}:
        yield from _exchange({},messages,path,audit,"local_export")
