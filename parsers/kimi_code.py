"""Kimi Code wire 1.4/1.5. Only the main agent's origin-tagged, delivered inputs create turns."""
from collections import deque
import json
from pathlib import Path

from ._transcript import add_text, add_usage, close_turn, count, decision_gate, parts, resolve_gate, rows, touch, utc
from .common import finish_step, make_step, make_turn, usage


def _native_id(value):
    # Kimi writes integers on UI messages and their string equivalents on loop events.
    return str(value) if type(value) in (str,int) else None


def _start(row, origin, ts, model, prompt_id):
    text, images, files = parts(row.get("input"))
    display = None
    for meta in origin.get("clientMetadata") or []:
        if not isinstance(meta, dict):
            continue
        if isinstance(meta.get("display_text"), str) and meta["display_text"]:
            display = meta["display_text"]
        composer = meta.get("kimi_code_composer") or {}
        for attachment in composer.get("attachments") or []:
            if isinstance(attachment, dict) and isinstance(attachment.get("path"), str):
                files.append(attachment["path"])
    typed = display if display is not None else text
    is_slash = origin.get("trigger") == "user-slash"
    if is_slash and display is None:
        # The expanded skill below this envelope can be thousands of words, all machine generated.
        typed = "/" + str(origin.get("skillName") or "") + (" " + origin["skillArgs"] if origin.get("skillArgs") else "")
    if not typed.strip() and not images and not files:
        return None
    turn = make_turn(ts, typed, model)
    turn.update(user_message_id=row.get("messageId") or row.get("promptId") or prompt_id,
                native_turn_id=_native_id(row.get("turnId")), source_prompt_id=row.get("promptId") or prompt_id, image_count=images,
                attached_files=list(dict.fromkeys(files)))
    if is_slash:
        if origin.get("skillSource") == "builtin":
            turn["builtin_slash_command"] = origin.get("skillName")
        else:
            turn["user_skill_invocations"] = [
                dict(name=origin.get("skillName"), path=origin.get("skillPath"), source=origin.get("skillSource"))]
    return turn


def _skill_loaded(turn, origin):
    for step in reversed(turn["steps"]):
        if step.get("skill_invoked") == origin.get("skillName"):
            source, path = origin.get("skillSource"), origin.get("skillPath")
            step["skill_source"] = source
            if source == "builtin":
                step["skill_invoked"] = None
            elif isinstance(path, str) and path.startswith(("/", "~/")):
                for field in ("invoked_paths", "target_paths"):
                    if path not in step[field]:
                        step[field].append(path)
            break


def _state(folder, audit):
    path = folder / "state.json"
    if path.is_file():
        try:
            obj = json.loads(path.read_bytes())
            if isinstance(obj, dict):
                return obj
        except (ValueError, OSError, UnicodeDecodeError) as e:
            audit.setdefault("state_read_errors", []).append({"path": str(path), "reason": type(e).__name__})
    return {}


def _parse_wire(folder, path, audit, *, events=None, state=None):
    state = _state(folder, audit) if state is None else state
    workspace = state.get("cwd") or state.get("workDir")
    workspace = workspace if isinstance(workspace, str) else None
    model, current, pending_prompt = None, None, None
    pending_request = None
    request_owner = None
    request_clock = None
    boundary_stream = False
    current_native = None
    turns, calls = [], {}
    active_native, step_owners, native_counts, step_clocks = {}, {}, {}, {}
    ended_runs = set()
    approvals, controls = {}, []
    queued_message_ids = deque()
    questions = {}
    errors_before = audit.get("invalid_json_lines", 0)
    stream = rows(path, audit, with_line_number=True) if events is None else enumerate(events,1)
    for ordinal, row in stream:
        locator = {"path":str(path), "line":row.get("_source_line",ordinal)}
        if row.get("_seq") is not None:
            locator.update(seq=row["_seq"],epoch=row.get("_epoch"))
        kind = row.get("type")
        if kind == "metadata":
            version = str(row.get("protocol_version", "unknown"))
            boundary_stream = events is None and version in {"1.4", "1.5"}
            count(audit.setdefault("protocol_versions", {}), version)
            continue
        if row.get("agentId", "main") != "main":
            count(audit, "non_main_wire_rows")
            continue
        if kind == "profile.bind":
            disclosure = row.get("environmentDisclosure") or {}
            workspace = workspace or disclosure.get("cwd")
            model = row.get("modelAlias") or model
            continue
        ts = utc(row.get("time"))
        if not ts:
            count(audit, "missing_event_time")
            if kind in {"turn.prompt","turn.steer","turn.cancel","interaction.request","interaction.resolved"}:
                boundary_stream = False
            continue
        if kind in {"turn.prompt","turn.steer","turn.cancel","interaction.request",
                    "turn.step.retrying","turn.step.interrupted","turn.ended"}:
            request_clock = None
        if kind == "turn.cancel":
            controls.append(dict(kind="turn_cancel",timestamp=ts,native_turn_id=_native_id(row.get("turnId")),
                                 actor="unknown",source_locator=locator))
        if kind == "agent.message.appended":
            meta = (row.get("message") or {}).get("meta") or {}
            origin = meta.get("origin") or {}
            if meta.get("source") == "input" and (origin.get("kind") == "user" or origin.get("trigger") == "user-slash"):
                queued_message_ids.append(meta.get("userMessageId") or meta.get("promptId"))
            continue
        if kind == "prompt.accepted":
            pending_prompt = row.get("promptId")
            continue
        if kind in ("turn.prompt", "turn.steer"):
            if kind == "turn.prompt":
                pending_request = None
                current_native = _native_id(row.get("turnId"))
            # A steer may arrive while an already-issued request is running.
            origin = row.get("origin") or {}
            if origin.get("kind") == "user" or origin.get("trigger") == "user-slash":
                prompt_id = queued_message_ids.popleft() if queued_message_ids else pending_prompt
                current = _start(row, origin, ts, model, prompt_id)
                pending_prompt = None
                if current:
                    current["source_locator"] = locator
                    n = _native_id(row.get("turnId")) or current_native
                    if n is not None:
                        current["native_turn_id"] = n
                        current_native = n
                        active_native[n] = current
                        native_counts[n] = native_counts.get(n, 0) + 1
                    if row.get("_submitted_at") and row["_submitted_at"] <= ts:
                        current["submitted_at"] = row["_submitted_at"]
                    turns.append(current)
                continue
            if origin.get("kind") == "skill_activation" and origin.get("trigger") == "model-tool" and current:
                _skill_loaded(current, origin)
            elif kind == "turn.prompt":
                # A new machine-only turn is independent of the human's preceding turn.
                current = None
                count(audit, "machine_prompt_turns")
            continue
        if kind == "interaction.request" and row.get("kind") in {"question", "approval"}:
            ident = row.get("id")
            if not ident:
                boundary_stream = False
                continue
            request = row.get("request") or {}
            n = _native_id(request.get("turnId"))
            owner = active_native.get(n) if n is not None else current
            cid = row.get("toolCallId") or request.get("toolCallId")
            if row["kind"] == "question":
                if ident not in questions:
                    questions[ident] = owner, ts, request, decision_gate(owner, "question", ident, ts, call_id=cid, locator=locator)
            else:
                if ident not in approvals:
                    approvals[ident] = ts, cid, owner, decision_gate(owner,"approval",ident,ts,call_id=cid,locator=locator)
            continue
        if kind == "interaction.resolved" and row.get("id") in approvals:
            when, cid, owner, gate = approvals.pop(row["id"])
            outcome = (row.get("response") or {}).get("decision")
            resolve_gate(gate, ts, decision=outcome, locator=locator)
            controls.append(dict(kind="permission_response", requested_at=when, timestamp=ts, call_id=cid,
                                 native_turn_id=owner.get("native_turn_id") if owner else None,
                                 decision=outcome, actor="unverified"))
            if owner is not None and ts >= when:
                owner.setdefault("pause_intervals", []).append(dict(started_at=when, ended_at=ts,
                    id=row["id"], evidence="permission_response", source_locator=locator))
            continue
        if kind == "interaction.resolved" and row.get("id") in questions:
            uid = row["id"]
            prior, requested_at, request, gate = questions.pop(uid)
            resolve_gate(gate, ts, locator=locator)
            prior_model = prior.get("model_name") if prior else model
            if prior is not None and ts >= requested_at:
                prior.setdefault("pause_intervals", []).append(dict(started_at=requested_at, ended_at=ts,
                                        id=uid, evidence="question_response", source_locator=locator))
            answers = (row.get("response") or {}).get("answers")
            if not isinstance(answers, dict):
                continue
            values = [value for choice in answers.values()
                      for value in (choice if isinstance(choice,list) else [choice])
                      if isinstance(value,str) and value.strip()]
            if values:
                gate["human_resolution"] = True
                current = make_turn(ts, "\n".join(values), prior_model)
                current.update(user_message_id=uid, user_input_kind="structured_answer",
                               source_locator=locator,
                               answer_parts=[dict(kind="question_answer", question_id=key,
                               question=next((q for q in (request.get("questions") or [])
                                              if isinstance(q,dict) and key in (q.get("id"),q.get("question"))),key),
                               question_role="assistant",answer_role="human", answer=value,
                               question_call_id=request.get("toolCallId")) for key,value in answers.items()])
                n = _native_id(request.get("turnId")) or (prior.get("native_turn_id") if prior else None) or current_native
                if n is not None:
                    current_native = n
                    current["native_turn_id"] = n
                    active_native[n] = current
                    native_counts[n] = native_counts.get(n,0) + 1
                turns.append(current)
                count(audit, "structured_human_answers")
            continue
        if kind == "llm.request":
            # Wire records have no shared request UUID. Pair the next receipt
            # with this request only when its reported model/alias corroborates it.
            overlap = pending_request is not None
            pending_request = row
            request_owner = current
            request_clock = ((ts, locator, row.get("turnStep")) if current is not None
                             and not overlap and row.get("kind") != "compaction" else None)
            if row.get("kind") != "compaction":
                model = row.get("model") or model
                if current:
                    current["model_name"] = model
        if kind == "usage.record":
            raw = row.get("usage") or {}
            keys = ("inputOther", "inputCacheRead", "inputCacheCreation", "output")
            if all(isinstance(raw.get(k), int) and raw[k] >= 0 for k in keys):
                measured = usage(*(raw[k] for k in keys))
                owner = request_owner if pending_request is not None else current
                bucket = "usage_in_human_turns" if owner else "usage_outside_human_turns"
                add_usage(audit.setdefault(bucket, usage()), measured)
                count(audit, bucket + "_rows")
                if owner:
                    add_usage(owner["usage"], measured)
                    reported = row.get("model")
                    reported = reported if isinstance(reported, str) and reported else None
                    requested = pending_request.get("model") if pending_request else None
                    paired = bool(isinstance(requested, str) and requested and reported
                                  and reported in (requested, pending_request.get("modelAlias")))
                    event = dict(measured, model_name=requested if paired else reported, timestamp=ts,
                                 is_single_request=paired or row.get("single_request_receipt") is True)
                    if paired:
                        event["request_timestamp"] = utc(pending_request.get("time"))
                        if request_clock and ts >= request_clock[0]:
                            owner.setdefault("model_intervals", []).append(dict(
                                started_at=request_clock[0], ended_at=ts, evidence="native_model_request",
                                source_locator=request_clock[1], result_locator=locator))
                        if isinstance(pending_request.get("thinkingEffort"), str):
                            event["thinking_effort"] = pending_request["thinkingEffort"]
                        if reported != requested:
                            event["source_model_alias"] = reported
                    owner.setdefault("usage_events", []).append(event)
            else:
                count(audit, "incomplete_usage_rows")
            pending_request = None
            request_clock = None
            continue
        if kind == "turn.ended" and current:
            n = _native_id(row.get("turnId"))
            if n is not None:
                ended_runs.add(n)
            owner = active_native.get(n) if n is not None else current
            if owner is not None:
                touch(owner, ts)
                if native_counts.get(n, 1) == 1:
                    owner.update(completed_at=ts,completion_evidence=kind)
        if kind != "context.append_loop_event":
            continue
        event = row.get("event") or {}
        et = event.get("type")
        native = _native_id(event.get("turnId"))
        if et in {"tool.call","tool.result"} and request_clock:
            # Some wire generations publish usage only after executing the tools.
            # The first model-produced invocation for this specific turn.step
            # closes the model-only prefix. Do not bridge across tool execution.
            step = event.get("step")
            if (et == "tool.call" and native is not None and step is not None and
                    request_clock[2] == f"{native}.{step}" and request_owner is not None and ts >= request_clock[0]):
                request_owner.setdefault("model_intervals", []).append(dict(
                    started_at=request_clock[0], ended_at=ts, evidence="native_model_request",
                    source_locator=request_clock[1], result_locator=locator))
            request_clock = None
        # Early wire versions put the transaction ID on the first loop step,
        # after its structured turn.prompt, but omit it from the prompt itself.
        if (et == "step.begin" and native is not None and native not in active_native
                and current is not None and current.get("native_turn_id") is None
                and current.get("user_input_kind") != "structured_answer"):
            current["native_turn_id"] = native
            current_native = native
            active_native[native] = current
            native_counts[native] = 1
        owner = active_native.get(native) if native is not None else current
        if et == "step.begin" and event.get("uuid"):
            step_owners[event["uuid"]] = owner
        if event.get("stepUuid") in step_owners:
            owner = step_owners[event["stepUuid"]]
        key = (native,event.get("step",event.get("stepUuid")))
        if et == "step.begin" and owner is not None and key[1] is not None:
            step_clocks[key] = owner, ts, event.get("uuid")
        elif et == "step.end" and key in step_clocks:
            caller, start, eid = step_clocks.pop(key)
            if ts >= start:
                caller.setdefault("execution_intervals", []).append(dict(started_at=start,ended_at=ts,
                                          id=eid,evidence="native_step",source_locator=locator))
        if et == "tool.result":
            entry = calls.get(event.get("toolCallId"))
            if entry:
                step, owner = entry
                result = event.get("result") or {}
                # Successful Read output can itself contain runner-looking diagnostics.
                finish_step(step, result, failed=bool(result.get("isError", False)))
                step["ended_at"] = ts
                step["result_locator"] = locator
                touch(owner, ts)
            else:
                count(audit, "unmatched_tool_results")
            continue
        if not owner:
            if et == "tool.call":
                count(audit, "unattributed_tool_calls")
            continue
        touch(owner, ts)
        if et == "content.part":
            part = event.get("part") or {}
            if part.get("type") == "text":
                add_text(owner, part.get("text"), ts, event.get("uuid"))
        elif et == "tool.call":
            cid = event.get("toolCallId")
            if cid and cid in calls:
                count(audit, "duplicate_tool_call_ids")
                continue
            step = make_step(event.get("name"), event.get("args") or {}, ts, workspace, cid)
            step.update(start_observed=True, source_locator=locator)
            if native is not None:
                step["native_turn_id"] = native
            owner["steps"].append(step)
            if cid:
                calls[cid] = (step, owner)
    if not turns:
        count(audit, "no_human_input_sessions")
        return None
    for turn in turns:
        close_turn(turn)
        clean_wire = events is None and audit.get("invalid_json_lines", 0) == errors_before
        turn["tool_history_status"] = "complete" if clean_wire and turn.get("completed_at") else "partial"
        if turn.get("native_turn_id") is not None:
            turn["run_tool_history_status"] = "complete" if clean_wire and turn["native_turn_id"] in ended_runs else "partial"
        if boundary_stream and clean_wire and turn.get("native_turn_id") is not None:
            if turn.get("completed_at"):
                turn["autonomy_boundary_status"] = "complete"
            elif turn.get("human_gates"):
                turn["autonomy_boundary_status"] = "observed_through_gate"
    return dict(session_id=state.get("id") or folder.name, client="kimi_code", workspace_path=workspace,
                title=state.get("title"), source_path=str(path), started_at=turns[0]["timestamp"],
                ended_at=max(t["ended_at"] for t in turns), turns=turns, control_events=controls)


def parse(home: Path, audit: dict):
    root = home / ".kimi-code" / "sessions"
    server = home / ".kimi-code" / "server" / "events"
    history = home / ".kimi-code" / "user-history"
    audit["available"] = root.is_dir() or server.is_dir() or history.is_dir()
    main = {}
    # All workspaces, including archived sessions. Never follow agents/agent-*.
    for folder in sorted(p for p in root.glob("*/*") if p.is_dir()):
        count(audit, "session_directories")
        main_path = folder / "agents" / "main" / "wire.jsonl"
        wire_files = list((folder / "agents").glob("*/wire.jsonl"))
        audit.setdefault("claimed_paths", []).extend(str(p) for p in sorted(wire_files))
        state = folder / "state.json"
        if state.is_file():
            audit["claimed_paths"].append(str(state))
        count(audit, "subagent_wires", sum(p != main_path for p in wire_files))
        if not main_path.is_file():
            count(audit, "missing_main_wires")
            continue
        count(audit, "main_wires")
        session = _parse_wire(folder, main_path, audit)
        if session:
            main[session["session_id"]] = session
    for path in sorted(server.glob("*.jsonl")):
        audit.setdefault("claimed_paths", []).append(str(path))
        count(audit, "server_event_files")
        candidate = next(read_discovered(path, audit), None)
        if candidate:
            sid = candidate["session_id"]
            if sid in main:
                _merge_server(main[sid], candidate, audit)
            else:
                candidate["source_format"] = "server_event_stream"
                main[sid] = candidate
                count(audit, "server_only_human_sessions")
        else:
            count(audit, "server_streams_without_human_input")
    human_text = {"".join(t["user_text"].split()) for s in main.values() for t in s["turns"]}
    for path in sorted(history.glob("*.jsonl")):
        audit.setdefault("claimed_paths", []).append(str(path))
        for record in rows(path, audit):
            body = record.get("content")
            if not isinstance(body, str) or not body.strip():
                continue
            if "".join(body.split()) in human_text:
                count(audit, "input_history_matching_turn_text")
            elif body.strip().startswith("/"):
                count(audit, "input_history_unlinked_slash_entries")
            else:
                count(audit, "input_history_without_delivery_evidence")
    yield from main.values()


def _server_events(path, audit, state):
    """Translate delivered main-agent transport events into the native decoder's units."""
    seen, billed = set(), set()
    submitted = {}
    workspace = None
    for line, record in rows(path, audit, with_line_number=True):
        envelope = record.get("envelope") or {}
        data = envelope.get("payload") or {}
        if not isinstance(data, dict) or not data or data.get("agentId", "main") != "main":
            continue
        seq = record.get("seq")
        eid = (envelope.get("epoch"), seq)
        if seq is not None:
            if eid in seen:
                continue
            seen.add(eid)
        kind = data.get("type")
        when = data.get("time") or envelope.get("timestamp")
        base = {"time":when,"agentId":"main","_source_line":line,"_seq":seq,"_epoch":envelope.get("epoch")}
        if kind in {"session.meta.updated","event.session.created"}:
            session = data.get("session") or {}
            state["id"] = session.get("id") or state["id"]
            state["title"] = session.get("title") or state.get("title")
            workspace = session.get("cwd") or workspace
            if workspace:
                yield dict(type="profile.bind", environmentDisclosure={"cwd":workspace})
        elif kind == "prompt.submitted" and data.get("promptId"):
            submitted[data["promptId"]] = utc(data.get("createdAt") or when)
        elif kind in {"turn.started","turn.steer"}:
            state["id"] = envelope.get("session_id") or state["id"]
            yield dict(data, **base, type="turn.prompt" if kind=="turn.started" else kind,
                       _submitted_at=submitted.get(data.get("promptId")),
                       input=data.get("input", data.get("prompt")), messageId=data.get("messageId") or data.get("userMessageId"))
        elif kind == "tool.call.started":
            yield dict(base, type="context.append_loop_event", event=dict(type="tool.call",
                turnId=data.get("turnId"), name=data.get("name"), args=data.get("args") or {},toolCallId=data.get("toolCallId")))
        elif kind == "tool.result":
            yield dict(base,type="context.append_loop_event",event=dict(type="tool.result",toolCallId=data.get("toolCallId"),
                result={"output":data.get("output"),"isError":bool(data.get("isError"))}))
        elif kind in {"turn.step.started","turn.step.completed"}:
            ident = data.get("stepId") or (data.get("turnId"),data.get("step"))
            yield dict(base,type="context.append_loop_event",event={"type":"step.begin" if
                     kind=="turn.step.started" else "step.end","turnId":data.get("turnId"),
                     "step":data.get("stepId") or data.get("step"),"uuid":data.get("stepId")})
            if kind=="turn.step.completed" and ident not in billed:
                billed.add(ident)
                yield dict(base,type="usage.record",usage=data.get("usage"),model=data.get("model"),single_request_receipt=True)
        elif kind in {"permission.approval.requested","event.approval.requested"}:
            yield dict(base,type="interaction.request",kind="approval",id=data.get("approval_id") or data.get("id"),
                       time=data.get("created_at") or when,toolCallId=data.get("toolCallId") or data.get("tool_call_id"),
                       request={"turnId":data.get("turnId",data.get("turn_id"))})
        elif kind in {"permission.approval.resolved","event.approval.resolved"}:
            yield dict(base,type="interaction.resolved",id=data.get("approval_id") or data.get("id"),
                       time=data.get("resolved_at") or when,response={"decision":data.get("decision")})
        elif kind == "event.question.requested":
            yield dict(base,type="interaction.request",id=data.get("question_id"),kind="question",
                       request={"turnId":data.get("turnId",data.get("turn_id")),
                                "toolCallId":data.get("toolCallId") or data.get("tool_call_id"),
                                "questions":data.get("questions")})
        elif kind == "event.question.answered":
            yield dict(base,type="interaction.resolved",id=data.get("question_id"),
                       response={"answers":data.get("answers")},time=data.get("resolved_at") or when)
        elif kind == "turn.ended":
            yield dict(base,type="turn.ended",turnId=data.get("turnId"))


def _merge_server(session, candidate, audit):
    # Both journals project the same session. Prove individual event identity
    # with a prompt/message identifier or a shared native tool call.
    original = session["turns"]
    available = list(original)
    native_usage = any(t["usage"]["is_observed"] for t in original)
    calls = {step["call_id"]:step for t in original for step in t["steps"] if step.get("call_id")}
    for extra in candidate["turns"]:
        keys = {v for v in (extra.get("source_prompt_id"), extra.get("user_message_id")) if v}
        match = next((t for t in available if keys.intersection((t.get("source_prompt_id"),t.get("user_message_id")))), None)
        native = extra.get("native_turn_id")
        if match is None and native is not None:
            candidates = [t for t in available if t.get("native_turn_id") == native
                          and "".join(t["user_text"].split()) == "".join(extra["user_text"].split())]
            if len(candidates) == 1:
                match = candidates[0]
        if match is None:
            call_ids = {s["call_id"] for s in extra["steps"] if s.get("call_id")}
            candidates = [t for t in available if any(s.get("call_id") in call_ids for s in t["steps"])]
            if len(candidates) == 1 and extra["user_text"] == candidates[0]["user_text"]:
                match = candidates[0]
        if match is not None:
            available.remove(match)
            if not match.get("native_turn_id") and native is not None:
                match["native_turn_id"] = native
            for name in ("execution_intervals","pause_intervals"):
                spans = match.setdefault(name, [])
                def identity(span):
                    return span.get("id") or (span["started_at"],span["ended_at"])
                known = {identity(v) for v in spans}
                spans.extend(v for v in extra.get(name,[]) if identity(v) not in known)
            if extra.get("human_gates"):
                gates = match.setdefault("human_gates", [])
                existing = {g["id"]:g for g in gates}
                for g in extra["human_gates"]:
                    old = existing.get(g["id"])
                    if old is None:
                        gates.append(g)
                    elif old.get("resolved_at") is None and g.get("resolved_at"):
                        resolve_gate(old,g["resolved_at"],human=g.get("human_resolution"),
                                     decision=g.get("decision"),locator=g.get("result_locator"))
            if not match.get("completed_at") and extra.get("completed_at"):
                match.update(completed_at=extra["completed_at"],completion_evidence=extra.get("completion_evidence"))
            if extra.get("submitted_at"):
                match["submitted_at"] = extra["submitted_at"]
            # A wire may have been truncated after recording the user's message.
            # Merge tool receipts only by their session-local native call identity.
            for step in extra["steps"]:
                cid = step.get("call_id")
                if not cid:
                    continue
                if cid not in calls:
                    calls[cid] = step
                    match["steps"].append(step)
                    count(audit, "server_only_tool_calls")
                elif calls[cid]["outcome"] == "unknown" and step["outcome"] in {"success","error"}:
                    calls[cid].update(outcome=step["outcome"],is_error=step["is_error"],ended_at=step.get("ended_at"))
                    if "result" in step:
                        calls[cid]["result"] = step["result"]
                    count(audit, "recovered_server_tool_receipts")
            if not native_usage and extra["usage"]["is_observed"]:
                match["usage"] = extra["usage"]
                match["usage_events"] = extra["usage_events"]
                count(audit, "server_usage_for_unmetered_wire_turns")
            count(audit, "server_turns_matching_wire")
            continue
        # A truncated native wire may still have charged work done after a missing
        # human turn. Preserve the additional turn without rebilling ambiguous usage.
        if native_usage:
            extra["usage"] = {**usage(is_exact_split=False), "is_observed":False}
            extra.pop("usage_events", None)
        extra["steps"] = [s for s in extra["steps"] if s.get("call_id") and s["call_id"] not in calls]
        calls.update({s["call_id"]:s for s in extra["steps"]})
        original.append(extra)
        count(audit, "additional_server_human_turns")
    original.sort(key=lambda t:t["timestamp"])
    session["started_at"] = original[0]["timestamp"]
    session["ended_at"] = max(t["ended_at"] for t in original)


def matches_discovered(path, head):
    lines = head.splitlines()
    if path.suffix.lower() not in (".jsonl", ".ndjson") or not lines:
        return False
    try:
        first = json.loads(lines[0])
    except (ValueError, UnicodeError):
        return False
    return (isinstance(first, dict) and first.get("kind") == "journal_header" and "epoch" in first
            and b'"envelope"' in head and b'"session_id"' in head and b'"agentId"' in head)


def read_discovered(path, audit):
    path = Path(path)
    state = {"id":path.stem}
    events = _server_events(path, audit, state)
    candidate = _parse_wire(path.parent, path, {}, events=events, state=state)
    if candidate:
        candidate.update(source_format="server_event_stream", assistant_text_observed=False)
        yield candidate
