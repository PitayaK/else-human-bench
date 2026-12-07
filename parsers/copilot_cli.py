"""GitHub Copilot CLI events.jsonl; protocol github/copilot-sdk bfdaceb1 (session-events.ts)."""
from collections import defaultdict
from pathlib import Path

from ._journal import add_counts, data_roots, grouped_sessions, header_rows, observed_until
from ._transcript import add_text, count, rows, utc
from .common import finish_step, make_step, make_turn, usage


FIELDS = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")


def matches_discovered(path, head):
    native = path.name == "events.jsonl" and "session-state" in path.parts
    for row in header_rows(head):
        data = row.get("data")
        if not isinstance(data, dict):
            continue
        if row.get("type") == "session.start" and isinstance(data.get("sessionId"), str):
            return native or bool(data.get("copilotVersion")) or data.get("producer") == "copilot-agent"
        if native and row.get("type") == "user.message" and "content" in data:
            return True
    return False


def _tokens(record):
    inp, out = record.get("inputTokens"),record.get("outputTokens")
    if any(type(n) is not int or n < 0 for n in (inp,out)):
        return None
    read, write = record.get("cacheReadTokens"),record.get("cacheWriteTokens")
    if all(type(n) is int and n >= 0 for n in (read,write)) and read + write <= inp:
        return usage(inp-read-write,read,write,out)
    return usage(None,None,None,None,inp+out,False)


def _residual(aggregate, detail):
    total = aggregate["total_tokens"] - detail["total_tokens"]
    if total <= 0:
        return None
    if aggregate["is_exact_split"] and (not detail["is_observed"] or detail["is_exact_split"]):
        delta = [aggregate[k] - (detail[k] or 0) for k in FIELDS]
        if min(delta) >= 0:
            return usage(*delta)
    return usage(None,None,None,None,total,False)


class _State:
    def __init__(self, path, audit):
        self.audit = audit
        self.sid = None
        self.path = path
        self.workspace = self.cwd = self.title = None
        self.turns = []
        self.current = None
        self.seen = set()
        self.humans = {}
        self.by_interaction = {}
        self.calls = {}
        self.proposals = {}
        self.manual_calls = set()
        self.responses = set()
        self.receipts = set()
        self.request_usage = defaultdict(usage)
        self.unlabelled_detail = False
        self.residual = {}
        self.child = self.has_children = self.machine = self.mixed = False

    def _checkpoint(self, data, ts):
        snapshot = data.get("accountingSnapshot") or data
        if not isinstance(snapshot,dict):
            return
        aggregates = snapshot.get("modelMetrics")
        agents = snapshot.get("agentMetrics")
        if isinstance(agents,dict):
            aggregates = (agents.get("main") or {}).get("modelMetrics")
        elif self.has_children:
            count(self.audit, "unseparated_child_rollups")
            return
        if self.machine or self.unlabelled_detail or not isinstance(aggregates,dict):
            return
        # Shutdown/checkpoint model metrics are cumulative. Only the difference
        # over per-call receipts observed through THIS checkpoint can supplement
        # the transcript. Retain the last valid per-model difference on resume.
        for model, info in aggregates.items():
            raw = info.get("usage") if isinstance(info,dict) else None
            aggregate = _tokens(raw) if isinstance(raw,dict) else None
            if not aggregate:
                continue
            detail = self.request_usage[model]
            if aggregate["total_tokens"] < detail["total_tokens"]:
                count(self.audit,"rollup_smaller_than_measured_usage")
                continue
            remainder = _residual(aggregate,detail)
            if remainder:
                event = dict(remainder,model_name=model,timestamp=ts,is_single_request=False)
                self.residual[model] = event
            elif aggregate["total_tokens"] == 0 and not detail["is_observed"]:
                self.residual[model] = dict(aggregate,model_name=model,timestamp=ts,is_single_request=False)
            else:
                self.residual.pop(model,None)

    def _start(self, row, data, ts):
        source = str(data.get("source") or "").lower()
        if source.startswith("skill-") or data.get("isAutopilotContinuation"):
            count(self.audit,"injected_continuations")
            return
        if (data.get("agentAuthored") or data.get("parentAgentTaskId") or data.get("causalDependencies")
                or data.get("hasSubmittedTask") is False or source.startswith("agent-")
                or source in {"system","agent","automation","heartbeat","subagent","cron"}):
            self.current = None
            self.machine = True
            count(self.audit,"machine_user_messages")
            return
        body = data.get("content")
        if not isinstance(body,str):
            body = ""
        items = [a for a in (data.get("attachments") or []) if isinstance(a,dict)]
        files = [a["path"] for a in items if isinstance(a.get("path"),str)]
        images = sum(a.get("type")=="image" or str(a.get("mimeType","")).startswith("image/") for a in items)
        if not body.strip() and not items:
            return
        uid = data.get("messageId") or row.get("id")
        if uid and uid in self.humans:
            count(self.audit,"duplicate_human_messages")
            return
        turn = make_turn(ts,body)
        turn.update(user_message_id=uid, attached_files=list(dict.fromkeys(files)), image_count=images)
        if type(data.get("turnId")) in (int,str) and str(data["turnId"]):
            turn["native_turn_id"] = str(data["turnId"])
        self.turns.append(turn)
        self.current = turn
        if uid:
            self.humans[uid] = turn
        if data.get("interactionId"):
            self.by_interaction[data["interactionId"]] = turn

    def _tool(self, cid, name, args, owner, ts):
        if not ts:
            count(self.audit,"tool_calls_without_time")
        if not isinstance(cid,str) or cid in self.calls or not isinstance(name,str) or not owner:
            return
        # Copilot file tools use path; CLI "view" and "create" are concrete
        # file operations. Preserve native tool names after normalizing targets.
        normalized = {"create":"Write","view":"Read"}.get(name,name)
        step = make_step(normalized,args,ts,self.cwd,cid)
        step.update(tool_name=name, start_observed=bool(ts))
        owner["steps"].append(step)
        self.calls[cid] = step,owner

    def add(self, row):
        event_id = row.get("id")
        if row.get("checkpoint") or event_id and event_id in self.seen:
            count(self.audit,"checkpoint_or_duplicate_rows")
            return
        if event_id:
            self.seen.add(event_id)
        kind, data = row.get("type"),row.get("data")
        if not isinstance(kind,str) or not isinstance(data,dict):
            return
        if row.get("agentId") or data.get("parentToolCallId") or kind == "subagent.started":
            self.has_children = True
            count(self.audit,"child_events")
            return
        ts = utc(row.get("occurredAt") or row.get("timestamp"))
        if kind == "session.start":
            sid = data.get("sessionId")
            if self.sid and sid != self.sid:
                self.mixed = True
            self.sid = sid
            self.child |= bool(data.get("detachedFromSpawningParentSessionId"))
        if kind in {"session.start","session.resume","session.context_changed"}:
            context = data.get("context") or data
            if isinstance(context,dict) and isinstance(context.get("cwd"),str):
                self.cwd = context["cwd"]
                self.workspace = self.workspace or self.cwd
        if kind == "session.title_changed":
            self.title = data.get("title") or self.title
        if kind == "user.message":
            self._start(row,data,ts)
            return
        if kind == "user_input.completed" and (data.get("answer") or data.get("attachments")):
            self._start(row,dict(data,content=data.get("answer"),attachments=data.get("attachments") or []),ts)
            return
        if kind in {"session.shutdown","session.usage_checkpoint"}:
            self._checkpoint(data,ts)
            return
        if self.child:
            return
        owner = self.current
        origin = data.get("originatingMessageId")
        if origin:
            owner = self.humans.get(origin)
        elif data.get("interactionId") in self.by_interaction:
            owner = self.by_interaction[data["interactionId"]]
        if kind == "tool.user_requested" or kind == "tool.execution_complete" and data.get("isUserRequested"):
            cid = data.get("toolCallId")
            if isinstance(cid,str):
                self.manual_calls.add(cid)
                existing = self.calls.pop(cid,None)
                if existing:
                    step, caller = existing
                    caller["steps"].remove(step)
                count(self.audit,"user_requested_tool_events")
            return
        if data.get("toolCallId") in self.manual_calls:
            return
        if kind == "assistant.turn_start" and owner and data.get("interactionId"):
            self.by_interaction[data["interactionId"]] = owner
        if (kind == "assistant.turn_start" and owner and origin and
                type(data.get("turnId")) in (int,str) and str(data["turnId"])):
            native = str(data["turnId"])
            if owner.get("native_turn_id") not in (None,native):
                owner.pop("native_turn_id",None)
                owner["run_boundary_status"] = "conflicting_native_runs"
            elif owner.get("run_boundary_status") != "conflicting_native_runs":
                owner["native_turn_id"] = native
        if kind == "assistant.message" and owner:
            mid = data.get("messageId") or event_id
            if mid and mid in self.responses:
                return
            if mid:
                self.responses.add(mid)
            add_text(owner,data.get("content"),ts,mid)
            owner["model_name"] = data.get("model") or owner["model_name"]
            for tool in data.get("toolRequests") or []:
                if isinstance(tool,dict) and isinstance(tool.get("toolCallId"),str):
                    self.proposals[tool["toolCallId"]] = tool,owner
            observed_until(owner,ts)
        elif kind == "tool.execution_start" and owner:
            cid = data.get("toolCallId")
            if cid in self.proposals:
                owner = self.proposals[cid][1]
            self._tool(cid,data.get("toolName"),data.get("arguments") or {},owner,ts)
            if cid in self.calls and type(data.get("turnId")) in (int,str):
                self.calls[cid][0]["native_turn_id"] = str(data["turnId"])
            observed_until(owner,ts)
        elif kind == "tool.execution_complete":
            cid = data.get("toolCallId")
            if cid not in self.calls and cid in self.proposals:
                proposal,caller = self.proposals[cid]
                self._tool(cid,proposal.get("name"),proposal.get("arguments") or {},caller,None)
            entry = self.calls.get(cid)
            if not entry:
                count(self.audit,"unmatched_tool_results")
                return
            step, caller = entry
            if isinstance(data.get("success"),bool):
                finish_step(step,data.get("result"),failed=not data["success"])
            step["ended_at"] = ts
            observed_until(caller,ts)
        elif kind == "assistant.usage" and owner:
            if data.get("initiator") not in (None,"user","agent"):
                self.has_children = True
                return
            info = data.get("accounting") or {}
            identity = (info.get("usageId") if isinstance(info,dict) else None) or data.get("apiCallId") or event_id
            if identity and identity in self.receipts:
                count(self.audit,"duplicate_usage_receipts")
                return
            measured = _tokens(data)
            if not measured:
                count(self.audit,"incomplete_usage_receipts")
                return
            if identity:
                self.receipts.add(identity)
            model = data.get("model")
            event = dict(measured, model_name=model, timestamp=ts, is_single_request=True)
            provider = data.get("provider")
            if isinstance(provider,dict) and isinstance(provider.get("id"),str):
                event["provider"] = provider["id"]
            if data.get("cacheTtlSeconds") in (300,3600) and measured["is_exact_split"]:
                long = measured["cache_write_tokens"] if data["cacheTtlSeconds"]==3600 else 0
                event.update(cache_write_1h_tokens=long,cache_write_5m_tokens=measured["cache_write_tokens"]-long)
            reasoning = data.get("reasoningTokens")
            if type(reasoning) is int and measured["is_exact_split"] and 0 <= reasoning <= measured["output_tokens"]:
                event["reasoning_tokens"] = reasoning
            owner.setdefault("usage_events",[]).append(event)
            add_counts(owner["usage"],measured)
            if isinstance(model,str) and model:
                add_counts(self.request_usage[model],measured)
            else:
                self.unlabelled_detail = True
            observed_until(owner,ts)
        elif kind == "assistant.turn_end" and owner:
            if ts:
                owner.update(completed_at=ts, completion_evidence=kind, tool_history_status="complete")
            observed_until(owner,ts)

    def finish(self):
        if self.child or self.mixed:
            count(self.audit,"detached_or_mixed_sessions")
            return
        if not self.turns:
            count(self.audit,"files_without_human_input")
            return
        sid = self.sid or (self.path.parent.name if self.path.name=="events.jsonl" else None)
        if not isinstance(sid,str) or not sid:
            count(self.audit,"missing_session_identity")
            return
        meta = dict(session_id=sid,client="github_copilot_cli",source_path=str(self.path),
                    workspace_path=self.workspace,title=self.title)
        for session in grouped_sessions(meta,self.turns,self.audit):
            if self.residual and all(bool(t["timestamp"])==bool(session["started_at"]) for t in self.turns):
                residual = usage()
                residual_events = list(self.residual.values())
                for e in residual_events:
                    add_counts(residual,e)
                session.update(unallocated_usage=residual,unallocated_usage_events=residual_events)
            yield session


def read_discovered(path, audit):
    state = _State(path,audit)
    for row in rows(path,audit):
        try:
            state.add(row)
        except (TypeError, AttributeError):
            count(audit,"invalid_event_fields")
    yield from state.finish()


def parse(home: Path, audit):
    roots = data_roots(home, ".copilot", "COPILOT_HOME")
    audit.update(available=any((root/"session-state").is_dir() or (root/"history-session-state").is_dir()
                               for root in roots), claimed_paths=[],
                 protected_roots=[str(root) for root in roots if root.is_dir()])
    for root in roots:
        folder = root / "session-state"
        for path in sorted(folder.glob("*/events.jsonl")):
            audit["claimed_paths"].append(str(path))
            yield from read_discovered(path,audit)
        # Older stores can contain flat files. Do not infer an event protocol
        # or a human session solely from the directory or extension.
        historical = sorted({*folder.glob("*.jsonl"), *(root/"history-session-state").glob("*.jsonl")})
        for path in historical:
            audit["claimed_paths"].append(str(path))
            try:
                with path.open("rb") as source:
                    recognized = matches_discovered(path,source.read(16384))
            except OSError as error:
                audit.setdefault("unreadable_files",[]).append({"path":str(path),"reason":type(error).__name__})
                continue
            if recognized:
                yield from read_discovered(path,audit)
            else:
                audit.setdefault("unrecognized_historical_files",[]).append(str(path))
