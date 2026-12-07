"""Qwen Code ChatRecord JSONL. Source: QwenLM/qwen-code 04942896, chatRecordingService.ts."""
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ._journal import add_counts, data_roots, grouped_sessions, header_rows, observed_until
from ._transcript import add_text, count, rows, utc
from .common import finish_step, make_step, make_turn, usage


def matches_discovered(path, head):
    for row in header_rows(head):
        msg = row.get("message")
        if (isinstance(row.get("sessionId"), str) and "parentUuid" in row and "uuid" in row
                and isinstance(msg, dict) and isinstance(msg.get("parts"), list)
                and row.get("type") in {"user", "assistant", "tool_result"}):
            return True
    return False


def _usage(raw):
    if not isinstance(raw, dict):
        return None
    total = raw.get("totalTokenCount")
    if type(total) is not int or total < 0:
        return None
    inp, out, cached = (raw.get(k) for k in ("promptTokenCount", "candidatesTokenCount", "cachedContentTokenCount"))
    reasoning = raw.get("thoughtsTokenCount", 0)
    tool = raw.get("toolUsePromptTokenCount", 0)
    # OpenAI-compatible backends can include reasoning in candidate tokens.
    # Reconcile against the native total, keeping unexplained totals unsplit.
    if all(type(x) is int and x >= 0 for x in (inp, out, cached, reasoning, tool)) and inp >= cached:
        if inp + tool + out + reasoning == total:
            return usage(inp - cached + tool, cached, 0, out + reasoning)
        if inp + tool + out == total and reasoning <= out:
            return usage(inp - cached + tool, cached, 0, out)
    return usage(None, None, None, None, total, False)


def _content(parts, payload):
    texts, paths, images = [], [], 0
    for p in parts:
        if p.get("thought"):
            continue
        if isinstance(p.get("text"), str):
            texts.append(p["text"])
        for k in ("inlineData", "fileData"):
            data = p.get(k)
            if isinstance(data, dict):
                images += str(data.get("mimeType", "")).startswith("image/")
                uri = data.get("fileUri")
                if isinstance(uri, str) and uri.startswith("file://"):
                    paths.append(unquote(urlsplit(uri).path))
    refs = [r for r in (payload.get("attachmentReferences") or []) if isinstance(r, dict)]
    for link in (payload.get("resourceLinks") or []):
        uri = link.get("uri") if isinstance(link, dict) else None
        if isinstance(uri, str) and uri.startswith("file://"):
            paths.append(unquote(urlsplit(uri).path))
    display = payload.get("displayText")
    return (display if isinstance(display, str) else "\n".join(texts),
            max(images, sum(str(r.get("mimeType", "")).startswith("image/") for r in refs)),
            list(dict.fromkeys(paths)), bool(refs))


class _State:
    def __init__(self, sid, path, audit):
        self.meta = dict(client="qwen_code", session_id=sid, source_path=str(path), workspace_path=None)
        self.audit = audit
        self.turns = []
        self.owners = {}
        self.current = None
        self.calls = {}
        self.pending = defaultdict(list)
        self.synthetic_ids = set()
        self.child = False

    def add(self, row):
        uid = row.get("uuid")
        if not isinstance(uid, str):
            count(self.audit, "records_without_native_id")
            return
        if uid in self.owners:
            count(self.audit, "duplicate_record_ids")
            return
        ts = utc(row.get("timestamp"))
        parent = row.get("parentUuid")
        owner = self.owners.get(parent) if parent is not None else None
        if parent is None and "parentUuid" not in row:
            owner = self.current
        self.owners[uid] = owner
        kind, subtype = row.get("type"), row.get("subtype")
        payload = row.get("systemPayload") or {}
        if not isinstance(payload, dict):
            payload = {}
        if row.get("agentId") or row.get("isSidechain") or row.get("agentRunId"):
            count(self.audit, "sidechain_rows")
            return
        self.meta["workspace_path"] = self.meta["workspace_path"] or row.get("cwd")
        lineage = row.get("forkedFrom")
        if isinstance(lineage, dict) and lineage.get("messageUuid") == uid and lineage.get("sessionId"):
            self.meta.setdefault("forked_from_id", lineage["sessionId"])
        if kind == "system":
            if subtype == "custom_title":
                self.meta["title"] = payload.get("customTitle")
            if subtype == "parent_session" and payload.get("parentSessionId"):
                self.child = True
            if subtype in {"managed_session_event_v1", "managed_session_commit_v1"}:
                count(self.audit, "uninterpreted_managed_records")
            if row.get("deliveredTurn") or row.get("backgroundTurn"):
                self.owners[uid] = None
            return
        message = row.get("message") or {}
        parts = [p for p in (message.get("parts") or []) if isinstance(p, dict)] if isinstance(message, dict) else []
        source = row.get("provenance")
        if (row.get("backgroundTurn") or row.get("teammateTurn")
                or source in {"goal_runtime","execution_output","system","mod_prompt","external_agent"}
                or subtype in {"agent_message","agent_mention","agent_launch_prompt","notification","cron"}):
            self.owners[uid] = None
            count(self.audit, "machine_rows")
            return
        if kind == "user":
            if source not in {None,"real_user"} or any("functionResponse" in p or "functionCall" in p for p in parts):
                self.owners[uid] = None
                return
            text, images, files, attached = _content(parts, payload)
            if not text.strip() and not images and not files and not attached:
                return
            t = make_turn(ts,text)
            t.update(user_message_id=uid,image_count=images,attached_files=files)
            self.turns.append(t)
            self.owners[uid] = self.current = t
            return
        if owner is None:
            if kind in {"assistant","tool_result"}:
                count(self.audit, "orphan_execution_rows")
            return
        if kind == "assistant":
            if source not in {None,"assistant_output"}:
                return
            model = row.get("model")
            if isinstance(model,str) and model:
                owner["model_name"] = model
            if measured := _usage(row.get("usageMetadata")):
                add_counts(owner["usage"],measured)
                event = dict(measured,model_name=model if isinstance(model,str) else None,timestamp=ts,is_single_request=True)
                reasoning = (row.get("usageMetadata") or {}).get("thoughtsTokenCount")
                if type(reasoning) is int and measured["is_exact_split"] and 0 <= reasoning <= measured["output_tokens"]:
                    event["reasoning_tokens"] = reasoning
                owner.setdefault("usage_events",[]).append(event)
            for n,p in enumerate(parts):
                if not p.get("thought"):
                    add_text(owner,p.get("text"),ts,uid,parent)
                call = p.get("functionCall")
                if not isinstance(call,dict) or not isinstance(call.get("name"),str):
                    continue
                if not ts:
                    count(self.audit,"tool_calls_without_time")
                cid = call.get("id")
                if not cid:
                    cid = f"{uid}:{n}"
                    self.synthetic_ids.add(cid)
                if cid in self.calls:
                    continue
                name = call["name"]
                args = call.get("args") or {}
                if isinstance(args,dict) and args.get("absolute_path"):
                    args = {**args, "file_path":args["absolute_path"]}
                step = make_step("Edit" if name == "replace" else name,args,ts,
                                 row.get("cwd") or self.meta["workspace_path"],cid)
                step.update(tool_name=name, start_observed=bool(ts))
                owner["steps"].append(step)
                self.calls[cid] = step,owner
                self.pending[id(owner),name].append(cid)
        elif kind == "tool_result":
            detail = row.get("toolCallResult") or {}
            for p in parts:
                response = p.get("functionResponse")
                if not isinstance(response,dict) or not isinstance(detail,dict):
                    continue
                cid = response.get("id") or detail.get("callId")
                name = response.get("name")
                candidates = self.pending[id(owner),name] if isinstance(name,str) else []
                if cid not in self.calls and len(candidates)==1 and (not cid or candidates[0] in self.synthetic_ids):
                    cid = candidates[0]
                if cid not in self.calls:
                    count(self.audit,"unmatched_tool_results")
                    continue
                step, actual = self.calls[cid]
                status = str(detail.get("status","")).lower()
                body = response.get("response")
                if status in {"success","error","cancelled","canceled"}:
                    finish_step(step,body,failed=status!="success")
                elif isinstance(body,dict) and ("error" in body or "output" in body):
                    finish_step(step,body,failed="error" in body)
                if cid in self.pending[id(actual),step["tool_name"]]:
                    self.pending[id(actual),step["tool_name"]].remove(cid)
                step["ended_at"] = ts
                observed_until(actual,ts)
        observed_until(owner,ts)


def read_discovered(path, audit):
    states = {}
    for row in rows(path,audit):
        sid = row.get("sessionId")
        if not isinstance(sid,str) or not sid:
            continue
        if sid not in states:
            states[sid] = _State(sid,path,audit)
        try:
            states[sid].add(row)
        except (TypeError, AttributeError):
            count(audit,"invalid_record_fields")
    for state in states.values():
        if state.child:
            count(audit,"subagent_sessions")
        elif state.turns:
            yield from grouped_sessions(state.meta,state.turns,audit)
        else:
            count(audit,"files_or_sessions_without_human_input")


def parse(home: Path, audit):
    roots = data_roots(home, ".qwen", "QWEN_RUNTIME_DIR", "QWEN_HOME")
    audit.update(available=any(root.is_dir() for root in roots), claimed_paths=[],
                 protected_roots=[str(root) for root in roots if root.is_dir()])
    for root in roots:
        for path in sorted((root/"projects").glob("*/chats/*.jsonl")):
            audit["claimed_paths"].append(str(path))
            yield from read_discovered(path,audit)
