"""OpenClaw/Pi conversation journal, including rotated .jsonl.reset and .deleted files."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

from ._transcript import add_text, add_usage, close_turn, count, parts, rows, touch, utc
from .common import finish_step, make_step, make_turn, usage


def matches_header(first):
    return (isinstance(first,dict) and first.get("type")=="session" and isinstance(first.get("id"),str)
            and isinstance(first.get("version"),int) and utc(first.get("timestamp")) is not None)


_METADATA = re.compile(r"^(?:Conversation info|Sender) \(untrusted metadata\):\s*\n```(?:json)?\n[\s\S]*?\n```\s*",re.I)
_GATEWAY_DATE = re.compile(r"^\[(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d{4}-\d\d-\d\d [^\]\n]{4,45}\]\s*")


def _body(txt):
    # Channels prepend verified gateway/system wrappers before two fenced JSON metadata blocks.
    if txt.startswith("System:") and "\nConversation info (untrusted metadata):" in txt:
        txt = txt[txt.index("Conversation info (untrusted metadata):"):]
    removed = False
    while m := _METADATA.match(txt):
        txt = txt[m.end():]
        removed = True
    return _GATEWAY_DATE.sub("", txt, count=1) if removed else txt


def _machine_prompt(txt, m):
    kind = m.get("provenance", {})
    if isinstance(kind,dict) and kind.get("kind") in {"inter_session","internal_system","heartbeat","cron"}:
        return True
    return (txt.startswith(("Read HEARTBEAT.md if it exists", "[cron:", "[Inter-session message]", "[Subagent Context]"))
            or (txt.startswith("A new session was started via /new or /reset") and "Session Startup" in txt))


def _usage(raw):
    if not isinstance(raw,dict):
        return None
    keys = ("input","cacheRead","cacheWrite","output")
    split = [raw.get(k) for k in keys]
    total = raw.get("totalTokens")
    if all(isinstance(x,int) and x>=0 for x in split) and (total is None or sum(split)==total):
        return usage(*split)
    if isinstance(total,int) and total>=0:
        return usage(None,None,None,None,total,False)
    return None


class _Node(NamedTuple):
    parent: str | None
    kind: str
    finish: str | None
    calls: tuple
    receipt_for: str | None


def _node(record):
    typ = record.get("type")
    msg = record.get("message") or {}
    if not isinstance(msg,dict):
        msg = {}
    if record.get("isFake") is True and isinstance(record.get("fakeData"),dict):
        kind = "ui_synthetic"
    elif typ == "message":
        kind = msg.get("role")
    elif typ in {"model_change","thinking_level_change"} or (
            typ == "custom" and record.get("customType")=="model-snapshot"):
        kind = "metadata"
    else:
        kind = "unknown"
    blocks = msg.get("content")
    declared = tuple(b.get("id") for b in blocks if isinstance(b,dict) and b.get("type")=="toolCall") if isinstance(blocks,list) else ()
    return _Node(record.get("parentId"),kind,msg.get("stopReason"),declared,msg.get("toolCallId"))


def _prompt_runs(turns, nodes, calls, invalid, audit):
    children = defaultdict(list)
    declarations = Counter()
    for key,n in nodes.items():
        children[n.parent].append(key)
        declarations.update(cid for cid in n.calls if isinstance(cid,str))
    terminal = {"stop","length","aborted","error"}
    for t in turns:
        prompt = t.get("user_message_id")
        if prompt not in nodes or prompt in invalid:
            continue
        # A prompt starts at a journal root or after a completed response;
        # input arriving inside a tool loop cannot establish a new run by itself.
        prior = nodes[prompt].parent
        visited = {prompt}
        while prior in nodes and prior not in visited and nodes[prior].kind in {"metadata","ui_synthetic"}:
            visited.add(prior)
            prior = nodes[prior].parent
        if visited.intersection(invalid) or (prior is not None and (
            prior not in nodes or prior in invalid or nodes[prior].kind != "assistant"
            or nodes[prior].finish not in terminal or nodes[prior].calls)):
            continue
        key, pending, matched = prompt, set(), []
        while len(children[key]) == 1:
            key = children[key][0]
            if key in visited or key in invalid:
                break
            visited.add(key)
            n = nodes[key]
            if n.kind == "metadata":
                continue
            if n.kind == "toolResult" and isinstance(n.receipt_for,str) and n.receipt_for in pending:
                pending.remove(n.receipt_for)
                continue
            if n.kind != "assistant" or pending:
                break
            if n.finish == "toolUse" and n.calls:
                if any(not isinstance(cid,str) or not cid or declarations[cid]!=1 or
                       cid not in calls or calls[cid][1] is not t for cid in n.calls):
                    break
                pending.update(n.calls)
                matched.extend(n.calls)
                continue
            if n.finish in terminal and not n.calls:
                run = "pi-prompt:" + prompt
                boundary = {"id":run, "basis":"pi_linked_tool_loop", "input_id":prompt, "terminal_id":key}
                t["run_boundary"] = boundary
                for cid in matched:
                    calls[cid][0]["run_boundary"] = boundary.copy()
                count(audit,"verified_pi_prompt_runs")
            break


def _link_context(turns, nodes, invalid, missing_parent):
    """Project native parent paths through journal metadata and paired receipts."""
    visible = {t.get("user_message_id") for t in turns}
    visible.update(m.get("id") for t in turns for m in t.get("messages", ()))
    visible.discard(None)

    def ancestor(mid):
        seen, receipts = {mid}, set()
        if mid not in nodes or mid in invalid or mid in missing_parent:
            return None, "unknown"
        parent = nodes[mid].parent
        while parent is not None:
            if not isinstance(parent,str) or parent in seen or parent in invalid or parent not in nodes:
                return None, "unresolved"
            seen.add(parent)
            node = nodes[parent]
            if parent in visible:
                if receipts and (node.kind != "assistant" or not receipts.issubset(node.calls)):
                    return None, "unresolved"
                return parent, "native_parent"
            if parent in missing_parent:
                return None, "unknown"
            if node.kind == "toolResult" and isinstance(node.receipt_for,str) and node.receipt_for:
                receipts.add(node.receipt_for)
            elif node.kind not in {"metadata","ui_synthetic"}:
                return None, "unresolved"
            parent = node.parent
        return None, "unresolved" if receipts else "root"

    for turn in turns:
        turn["parent_message_id"], turn["parent_status"] = ancestor(turn.get("user_message_id"))
        for message in turn.get("messages", ()):
            parent, status = ancestor(message.get("id"))
            message["parent_status"] = status
            if parent is not None:
                message["parent_id"] = parent
            else:
                message.pop("parent_id", None)


def _read(path, audit, *, label=None, indexed=None):
    stream = rows(path,audit)
    header = next(stream,None)
    if not matches_header(header):
        count(audit,"unrecognized_header")
        return
    sid = header["id"]
    if sid in (indexed or set()):
        count(audit,"machine_sessions")
        return
    cwd, current, model = header.get("cwd"), None, None
    turns, calls, seen = [], {}, set()
    unresolved = make_turn(utc(header["timestamp"]),"")
    nodes = {sid:_Node(None,"metadata",None,(),None)}
    node_owners, invalid, missing_parent, controls = {sid:None}, set(), set(), []
    graph_complete = True
    errors_before = audit.get("invalid_json_lines",0)
    known = label
    for r in stream:
        rid = r.get("id")
        if not isinstance(rid,str):
            rid = None
        node = _node(r)
        if rid and rid in seen:
            if nodes[rid] != node:
                invalid.add(rid)
            count(audit,"duplicate_journal_rows")
            continue
        if rid:
            seen.add(rid)
            nodes[rid] = node
        elif r.get("type") == "message":
            graph_complete = False
        parent = r.get("parentId")
        if "parentId" not in r or (parent is not None and not isinstance(parent,str)):
            graph_complete = False
            if rid:
                missing_parent.add(rid)
        active = node_owners.get(parent,unresolved) if isinstance(parent,str) else current if "parentId" not in r else None
        if rid:
            node_owners[rid] = active
        if r.get("type") == "model_change":
            model = r.get("modelId") or model
        if r.get("type") != "message":
            continue
        m = r.get("message")
        if not isinstance(m,dict):
            continue
        ts = utc(r.get("timestamp") or m.get("timestamp"))
        if not ts:
            count(audit, "missing_event_time")
            continue
        role = m.get("role")
        if node.kind == "ui_synthetic":
            controls.append({"kind":"synthetic_ui_message","role":role,"timestamp":ts,"source_message_id":rid})
            current = None
            if rid:
                node_owners[rid] = None
            count(audit,"synthetic_ui_messages")
            continue
        if role == "user":
            text, images, files = parts(m.get("content"))
            text = _body(text)
            if _machine_prompt(text, m):
                current = None
                count(audit,"machine_turns")
            elif text.strip() or images or files:
                current = make_turn(ts,text,model)
                current.update(user_message_id=rid,image_count=images,attached_files=files,
                               source_locator={"path":str(path),"id":rid})
                turns.append(current)
            else:
                current = None
            if rid:
                node_owners[rid] = current
            continue
        if role=="toolResult":
            pair=calls.get(m.get("toolCallId"))
            if pair:
                step,owner=pair
                finish_step(step,m.get("content"),failed=m.get("isError") if isinstance(m.get("isError"),bool) else None)
                step["ended_at"]=ts
                step["result_locator"]={"path":str(path),"id":rid}
                touch(owner,ts)
                if rid:
                    node_owners[rid] = owner
            continue
        if role!="assistant":
            continue
        if m.get("provider")=="qclaw":
            known=known or "qclaw"
        if not active:
            continue
        active["model_name"]=m.get("model") or model
        touch(active,ts)
        measured=_usage(m.get("usage"))
        if measured:
            active.setdefault("usage_events", []).append(dict(
                **measured, model_name=m.get("model"), provider=m.get("provider"),
                timestamp=ts, is_single_request=True))
            if measured["is_exact_split"] and (active["usage"]["is_exact_split"] or not active["usage"]["is_observed"]):
                add_usage(active["usage"],measured)
            else:
                active["usage"]=usage(None,None,None,None,active["usage"]["total_tokens"]+measured["total_tokens"],False)
        if m.get("stopReason") in {"stop","aborted","error"}:
            active.update(completed_at=ts,completion_evidence=m["stopReason"],tool_history_status="complete")
        content=m.get("content") or []
        if rid and not (isinstance(content,str) and content or isinstance(content,list) and any(
                isinstance(b,dict) and b.get("type")=="text" and b.get("text") for b in content)):
            # A tool-only response is a real branch anchor; its hidden body is not required.
            active.setdefault("messages", []).append({"role":"assistant", "id":rid,
                    "timestamp":ts, "text":"", "visibility":"metadata"})
        if isinstance(content,str):
            add_text(active,content,ts,r.get("id"),r.get("parentId"))
            continue
        for b in content:
            if not isinstance(b,dict):
                continue
            if b.get("type")=="text":
                add_text(active,b.get("text"),ts,r.get("id"),r.get("parentId"))
            elif b.get("type")=="toolCall":
                cid=b.get("id")
                if cid and cid in calls:
                    continue
                name=b.get("name") or "unknown"
                # OpenClaw exec is a shell call; Codex's unrelated 'exec' is a JS transport.
                step=make_step("exec_command" if name=="exec" else name,b.get("arguments") or {},ts,cwd,cid)
                step.update(tool_name=name,start_observed=bool(ts),source_locator={"path":str(path),"id":rid},
                            native_run_source_session_id=sid,source_message_id=rid)
                active["steps"].append(step)
                if cid:
                    calls[cid]=(step,active)
    if not turns:
        count(audit,"no_human_input_files")
        return
    for turn in turns:
        close_turn(turn)
    if graph_complete and audit.get("invalid_json_lines",0)==errors_before:
        _prompt_runs(turns,nodes,calls,invalid,audit)
    _link_context(turns,nodes,invalid,missing_parent)
    session=dict(client=known or "pi_transcript", session_id=sid, workspace_path=cwd,
                 started_at=turns[0]["timestamp"],ended_at=max(t["ended_at"] for t in turns),
                 source_path=str(path),turns=turns,control_events=controls,run_step_requires_native_id=True)
    if unresolved["steps"]:
        session["unassigned_steps"] = unresolved["steps"]
    if unresolved.get("messages"):
        session["unassigned_messages"] = unresolved["messages"]
    if unresolved["usage"]["is_observed"]:
        session.update(unallocated_usage=unresolved["usage"],unallocated_usage_events=unresolved["usage_events"])
    yield session


def read_discovered(path, audit):
    if "subagents" in path.parts:
        count(audit,"subagent_files")
        return
    yield from _read(path,audit)


def parse(home: Path, audit: dict):
    series = [(p,"qclaw" if p.name==".qclaw" else "openclaw")
              for p in [home/".qclaw",home/".openclaw",*sorted(home.glob(".openclaw-*"))] if p.is_dir()]
    audit.update(available=bool(series),claimed_paths=[],protected_roots=[str(p) for p,_ in series])
    for root,label in series:
        for folder in sorted(root.glob("agents/*/sessions")):
            index=folder/"sessions.json"
            machine=set()
            if index.is_file():
                audit["claimed_paths"].append(str(index))
                try:
                    mapping=json.loads(index.read_bytes())
                    if isinstance(mapping,dict):
                        for key,entry in mapping.items():
                            if isinstance(entry,dict) and (
                                any(x in str(key).split(":") for x in ("subagent","cron","heartbeat"))
                                or entry.get("spawnedBy")):
                                machine.add(entry.get("sessionId"))
                except (OSError,ValueError):
                    count(audit,"unreadable_session_indices")
            found = sorted(folder.glob("*.jsonl*"))
            for p in found:
                audit["claimed_paths"].append(str(p))
                if not re.search(r"\.jsonl(?:\.(?:reset|deleted|bak|backup)(?:\..*)?)?$",p.name):
                    count(audit,"unrecognized_rotation_or_sidecar")
                    continue
                count(audit,"transcript_files")
                yield from _read(p,audit,label=label,indexed=machine)


def matches_discovered(path,head):
    try:
        return matches_header(json.loads(head.splitlines()[0]))
    except (IndexError,UnicodeError,ValueError):
        return False
