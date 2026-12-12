"""Claude web/desktop conversation export format and local Chromium response snapshots."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from uuid import UUID

from ._transcript import add_text, close_turn, count, parts, touch, utc
from ._webcache import matched_entries, response
from .common import finish_step, make_step, make_turn
from .claude_code import _parse_file

ROOT_UUID = "00000000-0000-4000-8000-000000000000"


def matches_discovered(path,head):
    if path.suffix.lower()!=".json":
        return False
    if b'"chat_messages"' in head and b'"uuid"' in head:
        return True
    return path.name.lower()=="conversations.json" and b'"uuid"' in head and b'"mapping"' not in head


def _native(obj):
    return isinstance(obj,dict) and isinstance(obj.get("chat_messages"),list) and isinstance(obj.get("uuid"),str)


def _project_observation(copies):
    """Prove association only from native conversation metadata. Never store project IDs or prompt text."""
    ids = set()
    explicit_none = invalid = has_instructions = False
    for obj in copies:
        project = obj.get("project")
        fields = []
        if "project_uuid" in obj:
            fields.append(obj["project_uuid"])
        if isinstance(project, dict) and "uuid" in project:
            fields.append(project["uuid"])
        for raw in fields:
            if raw is None:
                explicit_none = True
                continue
            try:
                value = UUID(str(raw))
                if not value.int:
                    raise ValueError
                ids.add(value)
            except ValueError:
                invalid = True
        instruction_fields = [obj.get("project_instructions"), obj.get("project_prompt")]
        if isinstance(project, dict):
            instruction_fields.extend([project.get("instructions"), project.get("prompt")])
        has_instructions |= any(isinstance(v, str) and bool(v.strip()) for v in instruction_fields)
    if invalid or len(ids) > 1 or (ids and explicit_none):
        membership = "conflicting"
    elif ids:
        membership = "confirmed"
    else:
        membership = "none" if explicit_none else "unknown"
    context = {"membership": membership,
               "instructions": "present_without_decision_time" if has_instructions else "not_observed"}
    # Transient only: the L1 mirror pass must also reconcile native exports with
    # browser copies of the same conversation without persisting a project ID.
    fingerprint = hashlib.sha256(next(iter(ids)).bytes).hexdigest() if membership == "confirmed" else None
    return context, fingerprint


def _project_context(copies):
    return _project_observation(copies)[0]


def _single_generations(entries):
    """One native, terminated generation must belong uniquely to a human submission."""
    nodes = {m["uuid"]:m for m in entries if isinstance(m.get("uuid"),str) and m["uuid"]}
    replies = defaultdict(list)
    for msg in entries:
        if msg.get("sender") != "assistant":
            continue
        parent = msg.get("parent_message_uuid")
        seen = set()
        while isinstance(parent,str) and parent in nodes and parent not in seen:
            seen.add(parent)
            ancestor = nodes[parent]
            if ancestor.get("sender") == "human":
                replies[parent].append(msg)
                break
            parent = ancestor.get("parent_message_uuid")
    result = {}
    for uid, group in replies.items():
        if len(group) != 1:
            continue
        reply = group[0]
        human_ts, reply_ts = utc(nodes[uid].get("created_at")), utc(reply.get("created_at"))
        if (reply.get("parent_message_uuid") == uid and reply.get("uuid")
                and not reply.get("_run_conflict") and not nodes[uid].get("_run_conflict")
                and reply.get("stop_reason") in {"end_turn","stop_sequence","user_canceled","max_tokens","refusal"}
                and not reply.get("truncated") and human_ts and reply_ts and reply_ts >= human_ts):
            result[uid] = reply["uuid"]
    return result


def _session(obj,path,audit, *, project_observation=None):
    entries = [m for m in obj["chat_messages"] if isinstance(m,dict)]
    entries.sort(key=lambda m: (utc(m.get("created_at")) or "",m.get("sender") != "human",str(m.get("uuid") or "")))
    lineage = {m["uuid"]: m.get("parent_message_uuid") for m in entries if m.get("uuid")}
    generations = _single_generations(entries)
    turns, humans, tools = [], {}, {}
    current = None
    for msg in entries:
        ts=utc(msg.get("created_at"))
        if not ts:
            count(audit,"messages_without_time")
            continue
        role=msg.get("sender")
        content=msg.get("content") or []
        if role=="human":
            text,images,files=parts(content)
            text=text if text.strip() else msg.get("text") or ""
            attachments = [*(msg.get("attachments") or []),*(msg.get("files") or []),*(msg.get("sync_sources") or [])]
            for att in attachments:
                if isinstance(att,dict):
                    file=att.get("file_name") or att.get("filename") or att.get("name")
                    if isinstance(file,str):
                        files.append(file)
                    if str(att.get("file_type") or att.get("content_type") or att.get("file_kind") or "").lower().startswith("image"):
                        images+=1
            if not text.strip() and not images and not files and not attachments:
                current=None
                count(audit,"empty_human_messages")
                continue
            current=make_turn(ts,text,obj.get("model"))
            parent_id = msg.get("parent_message_uuid")
            is_root = parent_id == ROOT_UUID and ROOT_UUID not in lineage
            current.update(user_message_id=msg.get("uuid"),image_count=images,attached_files=list(dict.fromkeys(files)),
                           attachment_count=len(attachments), parent_message_id=None if is_root else parent_id,
                           parent_status="root" if is_root else "native_parent" if parent_id else "unknown",
                           tool_history_status="partial")
            turns.append(current)
            run = generations.get(msg.get("uuid"))
            if run:
                current.update(native_turn_id=run, run_boundary={"basis":"claude_chat_unique_terminal_generation",
                               "id":run, "human_message_uuid":msg["uuid"]})
            if msg.get("uuid"):
                humans[msg["uuid"]]=current
            continue
        if role!="assistant":
            continue
        owner=current
        parent=msg.get("parent_message_uuid")
        if parent:
            visited=set()
            while parent and parent in lineage and parent not in visited:
                if parent in humans:
                    break
                visited.add(parent)
                parent=lineage[parent]
            owner=humans.get(parent)
        if owner is None:
            count(audit,"unattributed_assistant_messages")
            continue
        touch(owner,ts)
        text,_,_=parts(content)
        prose=text if text.strip() else msg.get("text")
        blocks = content if isinstance(content,list) else []
        # A single native reply can straddle the next human choice. Its text
        # fragments share a message ID but have distinct completion times.
        if text.strip() and blocks:
            available = ts
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                available = max(available, utc(block.get("start_timestamp")) or ts,
                                utc(block.get("stop_timestamp")) or ts)
                if block.get("type") == "text":
                    add_text(owner, block.get("text"), available, msg.get("uuid"), msg.get("parent_message_uuid"))
                    touch(owner, available)
        elif prose:
            add_text(owner,prose,ts,msg.get("uuid"),msg.get("parent_message_uuid"))
        elif msg.get("uuid"):
            owner.setdefault("messages", []).append(dict(id=msg["uuid"], role="assistant", timestamp=ts,
                text="", visibility="metadata", parent_id=msg.get("parent_message_uuid")))
        returned = {b["tool_use_id"] for b in blocks if isinstance(b,dict) and b.get("type") == "tool_result"
                    and isinstance(b.get("tool_use_id"),str)}
        for block_index,block in enumerate(blocks):
            if not isinstance(block,dict):
                continue
            start=utc(block.get("start_timestamp")) or ts
            end=utc(block.get("stop_timestamp"))
            if end:
                touch(owner,end)
            if block.get("type")=="tool_use":
                cid=block.get("id")
                if cid and cid in tools:
                    continue
                step=make_step(block.get("name") or "unknown",block.get("input") or {},start,None,cid)
                step.update(start_observed=bool(utc(block.get("start_timestamp"))),
                            parent_message_id=msg.get("uuid"))
                run = generations.get(msg.get("parent_message_uuid"))
                if run and run == msg.get("uuid") and cid and (step["start_observed"] or cid in returned):
                    step.update(native_turn_id=run, native_run_source_session_id=obj["uuid"],
                                run_boundary={"basis":"claude_chat_call_in_terminal_generation","id":run,
                                              "block_index":block_index,"stop_reason":msg["stop_reason"]})
                if end:
                    # This finishes declaring a tool, not executing it.
                    step["declaration_ended_at"]=end
                owner["steps"].append(step)
                if cid:
                    tools[cid]=(step,owner)
            elif block.get("type")=="tool_result":
                item=tools.get(block.get("tool_use_id"))
                if item:
                    step,source=item
                    finish_step(step,block.get("content"),failed=block.get("is_error") if isinstance(block.get("is_error"),bool) else None)
                    # Results often have no own clock; do not invent an ending before the call.
                    if end and end >= max(step["timestamp"], step.get("declaration_ended_at") or step["timestamp"]):
                        step["ended_at"]=end
                        touch(source,end)
    if not turns:
        count(audit,"conversations_without_human_body")
        return None
    for turn in turns:
        close_turn(turn)
    project_context, binding = project_observation or _project_observation([obj])
    return dict(session_id=obj["uuid"],client="claude_chat", claude_project_context=project_context,
                _claude_project_binding=binding, workspace_path=None,title=obj.get("name"),
                started_at=turns[0]["timestamp"],ended_at=max(t["ended_at"] for t in turns),turns=turns,
                source_path=str(path),source_format="claude_conversation",run_step_requires_native_id=True)


def read_discovered(path,audit):
    try:
        obj=json.loads(path.read_bytes())
    except (OSError,ValueError):
        count(audit,"unreadable_json")
        return
    yield from export_sessions(obj,path,audit)


def export_sessions(obj,path,audit):
    accepted=False
    for item in obj if isinstance(obj,list) else [obj]:
        if _native(item):
            accepted=True
            s=_session(item,path,audit)
            if s:
                yield s
    if not accepted:
        count(audit,"unrecognized_document")


def _merge(snapshots,audit):
    # A response may contain the active branch only. Preserve messages from all
    # captured branches; for repeated IDs prefer a non-truncated full body.
    base={}
    messages={}
    node_edges=defaultdict(set)
    for p,obj in snapshots:
        base.update({k:v for k,v in obj.items() if k!="chat_messages" and v is not None})
        for m in obj["chat_messages"]:
            if not isinstance(m,dict):
                continue
            mid=m.get("uuid")
            if mid and m.get("parent_message_uuid") is not None:
                node_edges[mid].add((m.get("sender"), m.get("parent_message_uuid")))
            if not mid:
                # Explicit fallback identity includes sender, text and observed timestamp.
                mid=("body",m.get("sender"),m.get("created_at"),json.dumps(m.get("content") or m.get("text"),sort_keys=True))
            score = (not m.get("truncated",False),len(json.dumps(m,ensure_ascii=False)),m.get("updated_at") or "")
            if mid in messages:
                count(audit,"mirror_message_rows")
            if mid not in messages or score>messages[mid][0]:
                messages[mid]=(score,m)
    return dict(base,chat_messages=[dict(m,_run_conflict=True) if len(node_edges[mid])>1 else m
                                    for mid,(_,m) in messages.items()])


def _room_inputs(room_id, items, path, audit):
    groups=defaultdict(list)
    for mid,m in sorted(items.items()):
        meta=m.get("message_metadata") or {}
        author=m.get("account_user_id")
        if m.get("role")!="user" or meta.get("turn_trigger")!="chatgpt_messaging" or not author or m.get("deleted_at"):
            continue
        content=m.get("content")
        if not isinstance(content,dict):
            continue
        text=content.get("text")
        text=text if isinstance(text,str) else ""
        attachments=content.get("attachments") or []
        if not text.strip() and not attachments:
            continue
        ts=utc(m.get("created_at"))
        turn=make_turn(ts,text)
        turn.update(user_message_id=mid,ended_at=ts,attachment_count=len(attachments))
        for a in attachments:
            if not isinstance(a,dict):
                continue
            name=a.get("file_name") or a.get("name")
            if isinstance(name,str):
                turn["attached_files"].append(name)
            if str(a.get("mime_type") or a.get("content_type") or "").startswith("image/"):
                turn["image_count"]+=1
        digest=hashlib.sha256(str(author).encode()).hexdigest()[:16]
        groups[(digest,bool(ts))].append(turn)
    for (author,dated),turns in sorted(groups.items()):
        turns.sort(key=lambda t:(t["timestamp"] or "",t["user_message_id"]))
        count(audit,"shared_room_agent_directed_human_inputs",len(turns))
        yield dict(client="chatgpt_room",session_id=room_id+"~"+author,
                   turns=turns,started_at=turns[0]["timestamp"],ended_at=turns[-1]["timestamp"],
                   time_status="observed" if dated else "undated",tools_observed=False,
                   workspace_path=None,source_path=str(path),ownership_status="unverified",
                   ownership_reason="shared_room_author_identity_not_linked_to_local_reader")


def parse(home: Path, audit: dict):
    by_id=defaultdict(list)
    chatgpt={}
    chat_paths=defaultdict(set)
    indexed=set()
    remote=defaultdict(dict)
    room_rows=defaultdict(dict)
    room_paths={}
    audit["claimed_paths"]=[]
    for p,kind,sid,start in matched_entries(home,audit):
        audit["claimed_paths"].append(str(p))
        obj=response(p,start,audit)
        if not isinstance(obj,dict):
            continue
        if kind=="chatgpt_index":
            for entry in obj.get("items") or []:
                if isinstance(entry,dict) and isinstance(entry.get("id"),str):
                    indexed.add(entry["id"])
                    if isinstance(entry.get("mapping"),dict) and entry["mapping"]:
                        chat_paths[entry["id"]].add(str(p))
                        chatgpt.setdefault(entry["id"],(p,entry))
            continue
        if kind=="chatgpt_room":
            room_paths.setdefault(sid,p)
            for m in obj.get("items") or []:
                if isinstance(m,dict) and m.get("id"):
                    room_rows[sid][m["id"]]=m
            continue
        if kind=="claude_remote":
            for m in obj.get("data") or []:
                if isinstance(m,dict) and m.get("uuid") and isinstance(m.get("type"),str):
                    remote[sid][m["uuid"]]=(p,dict(m,timestamp=m.get("created_at") or m.get("timestamp")))
            continue
        if kind=="claude_chat" and "snapshot" in obj:
            item=obj.get("snapshot")
            if isinstance(item,dict) and item.get("conversation_uuid")==sid:
                obj=dict(item,uuid=sid,name=item.get("snapshot_name"))
            else:
                count(audit,"empty_shared_snapshot")
                continue
        if kind=="claude_chat" and _native(obj) and obj["uuid"]==sid:
            by_id[sid].append((p,obj))
            count(audit,"claude_response_snapshots")
        elif kind=="chatgpt" and (obj.get("conversation_id") or obj.get("id") or sid)==sid:
            mapping=obj.get("mapping")
            if not isinstance(mapping,dict):
                mapping={}
                messages=obj.get("messages") or []
                humans=defaultdict(set)
                for m in messages:
                    if isinstance(m,dict) and (m.get("author") or {}).get("role")=="user" and m.get("id"):
                        exchange=(m.get("metadata") or {}).get("turn_exchange_id")
                        if isinstance(exchange,str) and exchange:
                            humans[exchange].add(m["id"])
                for m in messages:
                    if isinstance(m,dict) and m.get("id") and isinstance(m.get("author"),dict):
                        meta=m.get("metadata") or {}
                        parent=meta.get("parent_id")
                        if not parent and m["author"].get("role")!="user" and meta.get("turn_exchange_id"):
                            possible = humans[meta["turn_exchange_id"]]
                            parent=next(iter(possible)) if len(possible)==1 else None
                        mapping[m["id"]]={"id":m["id"],"message":m,"parent":parent,
                                          "_missing_parent":parent is None and "parent_id" not in meta}
            if mapping:
                chat_paths[sid].add(str(p))
                prior=chatgpt.get(sid)
                merged=dict(prior[1]["mapping"]) if prior else {}
                for mid,node in mapping.items():
                    previous=merged.get(mid) or {}
                    if not isinstance(node,dict):
                        continue
                    old_meta=((previous.get("message") or {}).get("metadata") or {})
                    new_meta=((node.get("message") or {}).get("metadata") or {})
                    conflict=previous.get("_run_conflict") or any(old_meta.get(k) and new_meta.get(k)
                                and old_meta[k]!=new_meta[k] for k in ("working_turn_id","turn_exchange_id"))
                    chosen=node if not previous.get("message") or len(json.dumps(node))>len(json.dumps(previous)) else previous
                    merged[mid]=dict(chosen,_run_conflict=True) if conflict else chosen
                old=prior[1] if prior else {}
                chatgpt[sid]=(p,dict(old,**{k:v for k,v in obj.items() if k not in ("mapping","messages") and v is not None}))
                chatgpt[sid][1].update(conversation_id=sid,mapping=merged)
                count(audit,"chatgpt_response_snapshots")
            else:
                count(audit,"chatgpt_response_without_message_nodes")
        else:
            count(audit,"unrecognized_response_schema")
    audit.update(available=bool(by_id or chatgpt or remote or room_rows),native_conversation_ids=len(by_id),
                 chatgpt_conversation_ids=len(chatgpt),chatgpt_index_ids_without_cached_body=len(indexed-chatgpt.keys()),
                 chatgpt_room_messages_without_confirmed_agent_reply=sum(len(g) for g in room_rows.values()))
    # These are shared room items, which can be user posts or machine callbacks.
    # The per-author IDs do not identify the reader; don't charge the whole room.
    audit["room_message_trigger_types"] = dict(sorted(Counter(
        str((m.get("message_metadata") or {}).get("turn_trigger") or "unspecified")
        for group in room_rows.values() for m in group.values()).items()))
    audit["room_personal_attribution"] = "shared_room_author_identity_not_linked_to_local_reader"
    for sid,group in sorted(room_rows.items()):
        yield from _room_inputs(sid,group,room_paths[sid],audit)
    for sid,group in sorted(remote.items()):
        ordered=sorted(group.values(),key=lambda item:utc(item[1]["timestamp"]) or "")
        session=_parse_file(ordered[0][0],audit,{},set(),records=[r for _,r in ordered])
        if session:
            session.update(client="claude_remote",session_id=sid)
            yield session
        else:
            count(audit,"remote_sessions_without_human_input")
    for sid,snapshots in sorted(by_id.items()):
        s=_session(_merge(snapshots,audit),snapshots[0][0],audit,
                   project_observation=_project_observation(obj for _, obj in snapshots))
        if s:
            s["source_paths"] = sorted({str(p) for p,_ in snapshots})
            yield s
    if chatgpt:
        from ._exports import chatgpt_sessions
        for sid,(path,obj) in chatgpt.items():
            for session in chatgpt_sessions(obj,path,audit):
                session["source_paths"] = sorted(chat_paths[sid])
                yield session
