"""Claude Code JSONL adapter. Human turns, tool receipts, and streaming usage have different IDs."""
import hashlib
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from ._transcript import add_text, add_usage, close_turn, count, decision_gate, parts, resolve_gate, rows, touch, utc
from .common import finish_step, make_step, make_turn, usage


_USAGE_FIELDS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
_ENVELOPE = re.compile(r"^\s*<(system-reminder|preview-annotation-context|environment_context)\b[^>]*>[\s\S]*?</\1>\s*")
_COMMAND = re.compile(r"^\s*<command-name>([^<]+)</command-name>[\s\S]*?(?:<command-args>([\s\S]*?)</command-args>|$)")


def _human_text(text):
    stripped = text.lstrip()
    if stripped.startswith(("<task-notification>", "<local-command-caveat>", "<local-command-stdout>",
                            "[Request interrupted by user", "This session is being continued from a previous conversation")):
        return ""
    if match := _COMMAND.match(text):
        return " ".join(x for x in (match[1], match[2]) if x).strip()
    while match := _ENVELOPE.match(text):
        text = text[match.end():]
    return text


def _fingerprint(text):
    return hashlib.sha256(text.strip().encode()).digest()


def _offered_launch(result):
    # This connector returns an offer, even though its tool name says spawn_task.
    # A successful receipt confirms the chip was shown, not that a child was started.
    text = parts(result)[0].casefold()
    return "chip is showing for the user" in text and "can start it" in text


def _id(value):
    return value if isinstance(value, str) and value.strip() else None


def _internal_user_event(row):
    """Native wrappers can link visible ancestors without contributing a human message."""
    if row.get("isMeta") or (row.get("origin") or {}).get("kind") == "task-notification":
        return True
    content = (row.get("message") or {}).get("content") if isinstance(row.get("message"),dict) else None
    if isinstance(content,list) and content and all(isinstance(b,dict) and b.get("type")=="tool_result" for b in content):
        return True
    text = (content if isinstance(content,str) else parts(content)[0]).strip()
    return bool(re.fullmatch(r"\[Request interrupted by user(?: for tool use)?\]", text) or
                re.fullmatch(r"<local-command-stdout>[\s\S]*?</local-command-stdout>", text))


def _set_call_runs(calls, declarations, receipts, audit):
    """A Claude prompt spans multiple API requests. The result row identifies its prompt."""
    for cid, observations in receipts.items():
        if cid not in calls:
            continue
        step, owner = calls[cid]
        starts = declarations[cid]
        uuids = {u for u, _, _ in starts if u}
        messages = {m for _, m, _ in starts if m}
        source_sessions = {s for _, _, s in starts if s}
        source_sessions.update(s for _, _, s, _ in observations if s)
        prompt_ids = {p for p, _, _, _ in observations if p}
        invalid_parent = any(u and u not in uuids for _, u, _, _ in observations)
        if (len(prompt_ids) > 1 or invalid_parent or len(source_sessions) > 1 or
                len(messages) > 1 or (not messages and len(uuids) > 1)):
            step["run_boundary_conflict"] = True
            if len(prompt_ids) > 1 and not invalid_parent and len(source_sessions) <= 1 and len(messages) <= 1:
                candidates = set(prompt_ids)
                if owner and owner.get("native_turn_id"):
                    candidates.add(owner["native_turn_id"])
                step["candidate_native_turn_ids"] = sorted(candidates)
            count(audit, "conflicting_call_prompt_links")
            continue
        if not prompt_ids:
            continue
        prompt = next(iter(prompt_ids))
        # Prefer the native row explicitly pointing to its tool-use message.
        row = min((r for r in observations if r[0] == prompt), key=lambda r:(r[1] is None, r[3]))
        step["native_turn_id"] = prompt
        step["run_boundary"] = {"id":prompt, "basis":"claude_tool_result_prompt_id",
                                "receipt_record":row[3]}
        if row[1]:
            step["run_boundary"]["source_tool_assistant_uuid"] = row[1]
        if source_sessions:
            step["native_run_source_session_id"] = next(iter(source_sessions))
        if owner and owner.get("native_turn_id") not in (None, prompt):
            step["run_boundary_conflict"] = True
            step["candidate_native_turn_ids"] = sorted({owner["native_turn_id"], prompt})
            count(audit, "conflicting_call_parent_prompt_ids")


def _preserve_parent_context(turns, unassigned, edges, source_parents, accepted_ids, audit):
    """Recover explicit visible parent paths independently of statistical message ownership."""
    attached, messages = {}, {m["id"]:m for m in unassigned if m.get("id")}
    for t in turns:
        for m in t.get("messages", []):
            if m.get("id"):
                messages[m["id"]] = m
                attached[m["id"]] = t.get("user_message_id")

    for turn in turns:
        if id(turn) not in source_parents:
            continue
        parent = source_parents[id(turn)]
        chain, visited = [], set()
        while parent:
            if parent in visited:
                reason = "cyclic_source_edges"
                break
            if parent in accepted_ids:
                parent = accepted_ids[parent]
                reason = "cyclic_source_edges" if parent == turn.get("user_message_id") else "native_parent"
                break
            if parent not in edges:
                reason = "missing_source_parent"
                break
            visited.add(parent)
            previous, boundary = edges[parent]
            if parent in messages and boundary not in {"conflicting_source_edges", "sidechain_boundary"}:
                chain.append(messages[parent])
            if boundary:
                reason = boundary
                parent = None
                break
            parent = previous
        else:
            reason = "root"

        anchor = parent if reason in {"native_parent","missing_source_parent"} else None
        chain.reverse()
        matched = 0
        if reason == "native_parent":
            # Retain the already-attached prefix in its ordinary assistant view.
            # Orphans and wrongly attached siblings remain independent context evidence.
            for m in chain:
                if attached.get(m["id"]) != parent:
                    break
                anchor = m["id"]
                matched += 1
        if (matched == len(chain) and anchor == turn.get("parent_message_id") and
                (reason == "native_parent" or (reason == "root" and turn.get("parent_status") == "root")
                 or (reason == "missing_source_parent" and anchor is not None))):
            continue
        if not chain and reason == "root":
            # Explicit parentless system roots cut the chronological fallback.
            turn.update(parent_status="root", parent_message_id=None)
            continue
        turn["context_before_messages"] = [{**m, "native_parent_id":edges[m["id"]][0]} for m in chain[matched:]]
        turn["context_before_anchor"] = {"status":reason, "id":anchor}
        count(audit, "recovered_native_parent_paths")


def _parse_file(path, audit, spawned, all_usage_ids, *, records=None):
    turns, calls, billed, seen_rows = [], {}, {}, set()
    owners, context_nodes = {}, {}
    edges, source_parents, accepted_ids = {}, {}, {}
    row_times, message_parents = {}, {}
    unassigned_steps, unassigned_messages, controls = [], [], []
    message_models = {}
    call_declarations, receipt_prompt_ids = defaultdict(set), defaultdict(set)
    workspace, title, current = None, None, None
    sidechain_found = False

    def start(content, ts, message_id, kind, prompt_id):
        nonlocal current
        text, images, attachments = parts(content)
        text = _human_text(text)
        doc_count = sum(isinstance(b, dict) and b.get("type") in ("file", "document")
                        for b in content) if isinstance(content, list) else 0
        if not text.strip() and not images and not doc_count:
            return
        current = make_turn(ts, text)
        current.update(user_message_id=message_id, user_input_kind=kind, image_count=images,
                       attached_files=attachments, document_count=doc_count, usage_by_message={},
                       source_locator=locator, tool_history_status="complete" if records is None else "partial")
        if _id(prompt_id):
            current["native_turn_id"] = prompt_id
        if "parentUuid" in row:
            source_parents[id(current)] = _id(row["parentUuid"])
            current["parent_message_id"] = context_nodes.get(row["parentUuid"], row["parentUuid"])
            current["parent_status"] = "native_parent" if current["parent_message_id"] else "root"
        if message_id:
            accepted_ids[message_id] = message_id
            if _id(row.get("uuid")):
                accepted_ids[row["uuid"]] = message_id
            owners[message_id] = current
            context_nodes[message_id] = message_id
        turns.append(current)
        return current

    hasher = hashlib.sha256()
    errors_before = audit.get("invalid_json_lines", 0)
    stream = rows(path, audit, hasher=hasher, with_line_number=True) if records is None else enumerate(records, 1)
    for ordinal, row in stream:
        kind = row.get("type")
        uid, parent = row.get("uuid"), row.get("parentUuid")
        if _id(uid):
            boundary = None
            if row.get("isSidechain"):
                boundary = "sidechain_boundary"
            elif row.get("isCompactSummary") or row.get("subtype") == "compact_boundary":
                boundary = "compaction_boundary"
            elif "parentUuid" not in row or (parent is not None and not _id(parent)):
                boundary = "missing_source_parent"
            elif kind == "user" and not _internal_user_event(row):
                # Retained inputs become anchors. An unobserved input stays a gap.
                boundary = "unobserved_input_boundary"
            edge = (_id(parent), boundary)
            if uid in edges and edges[uid] != edge:
                edge = (None, "conflicting_source_edges")
            edges[uid] = edge
        locator = {"path":str(path), "uuid":uid} if uid else {"path":str(path),
                  "line" if records is None else "record":ordinal}
        owner = owners.get(parent) if parent else current
        if uid:
            owners.setdefault(uid, owner)
            context_nodes.setdefault(uid, context_nodes.get(parent, parent))
        if row.get("isSidechain"):
            sidechain_found = True
            count(audit, "sidechain_rows")
            continue
        if kind == "custom-title":
            title = row.get("customTitle") or title
            continue
        if kind not in ("user", "assistant", "attachment"):
            continue
        msg = row.get("message") or {}
        if not isinstance(msg, dict):
            continue
        ts = utc(row.get("timestamp"))
        if not ts:
            count(audit, "missing_event_time")
            continue
        if _id(uid):
            row_times[uid] = ts
        workspace = workspace or row.get("cwd")
        if kind == "assistant":
            raw = msg.get("usage")
            mid = msg.get("id")
            if mid and _id(parent):
                message_parents.setdefault(mid, parent)
            native_model = msg.get("model")
            if mid and isinstance(native_model, str) and native_model and native_model != "<synthetic>":
                message_models.setdefault(mid, set()).add(native_model)
            if isinstance(raw, dict):
                count(audit, "usage_rows")
                if not mid:
                    count(audit, "usage_without_message_id")
                elif all(isinstance(raw.get(k), int) and raw[k] >= 0 for k in _USAGE_FIELDS):
                    measured = usage(*(raw[k] for k in _USAGE_FIELDS))
                    measured.update(timestamp=ts, is_single_request=True)
                    creation = raw.get("cache_creation")
                    if isinstance(creation, dict):
                        short = creation.get("ephemeral_5m_input_tokens")
                        long = creation.get("ephemeral_1h_input_tokens")
                        if (type(short) is int and type(long) is int and min(short, long) >= 0
                                and short + long == measured["cache_write_tokens"]):
                            measured.update(cache_write_5m_tokens=short, cache_write_1h_tokens=long)
                    # Largest complete snapshot, last on a tie; the message keeps its first observed owner.
                    if mid not in billed or measured["total_tokens"] >= billed[mid][1]["total_tokens"]:
                        billed[mid] = (billed[mid][0] if mid in billed else owner), measured
                else:
                    count(audit, "incomplete_usage_rows")
        content = msg.get("content")
        blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
        for block in blocks:
            if kind == "assistant" and block.get("type") == "tool_use" and (cid := _id(block.get("id"))):
                call_declarations[cid].add((_id(uid), _id(msg.get("id")), _id(row.get("sessionId"))))
            if kind == "user" and block.get("type") == "tool_result" and (cid := _id(block.get("tool_use_id"))):
                receipt_prompt_ids[cid].add((_id(row.get("promptId")), _id(row.get("sourceToolAssistantUUID")),
                                             _id(row.get("sessionId")), ordinal))
        if uid:
            if uid in seen_rows:
                count(audit, "duplicate_native_rows")
                continue
            seen_rows.add(uid)
        if kind == "attachment":
            a = row.get("attachment") or {}
            if a.get("type") == "queued_command" and a.get("commandMode") == "prompt":
                start(a.get("prompt"), ts, a.get("source_uuid") or uid, "queued_prompt", a.get("promptId"))
                count(audit, "queued_human_prompt_rows")
            elif a.get("type") == "file" and current and isinstance(a.get("filename"), str):
                # Only files attached to user input. Auto-loaded nested_memory is a different type.
                if a["filename"] not in current["attached_files"]:
                    current["attached_files"].append(a["filename"])
            continue
        if kind == "user":
            prose = content if isinstance(content,str) else parts(content)[0]
            if re.fullmatch(r"\[Request interrupted by user(?: for tool use)?\]",prose.strip()):
                controls.append(dict(kind="interrupted",actor="human",timestamp=ts,source_locator=locator,
                                     parent_message_id=context_nodes.get(parent,parent)))
                continue
            results = [b for b in blocks if b.get("type") == "tool_result"]
            for result in results:
                entry = calls.get(result.get("tool_use_id"))
                if not entry:
                    count(audit, "unmatched_tool_results")
                    continue
                step, owner = entry
                finish_step(step, result.get("content"), failed=bool(result.get("is_error", False)))
                if (step["outcome"] == "success" and step["tool_name"].endswith("spawn_task")
                        and _offered_launch(step.get("result"))):
                    step["human_start_offer"] = True
                step["ended_at"] = ts
                step["result_locator"] = locator
                if owner is not None:
                    touch(owner, ts)
                answer = row.get("toolUseResult")
                gate = next((g for g in (owner or {}).get("human_gates",[])
                             if g.get("call_id") == step.get("call_id")), None)
                if gate is not None:
                    resolve_gate(gate, ts, locator=locator)
                if step["tool_name"] == "AskUserQuestion" and isinstance(answer, dict) and not step["is_error"]:
                    fields = answer.get("answers")
                    if isinstance(fields, dict):
                        texts = []
                        for value in fields.values():
                            candidates = value if isinstance(value, list) else [value]
                            texts.extend(a for a in candidates if isinstance(a, str) and a.strip()
                                         and not re.match(r"^\[(?:user (?:dismissed|cancelled|canceled|skipped)|no (?:answer|response))", a, re.I))
                        if texts:
                            if gate is not None:
                                gate["human_resolution"] = True
                            answered = start("\n".join(texts), ts, uid, "structured_answer", row.get("promptId"))
                            if answered:
                                args = step.get("arguments")
                                questions = args.get("questions") or [] if isinstance(args, dict) else []
                                answered["answer_parts"] = [dict(kind="question_answer", question=q,
                                    answer=a, question_role="assistant", answer_role="human",
                                    question_call_id=step.get("call_id"),
                                    options=next((x.get("options", []) for x in questions if isinstance(x,dict)
                                                  and x.get("question") == q), []))
                                    for q,a in fields.items()]
                            count(audit, "structured_human_answers")
            origin = row.get("origin") or {}
            if (row.get("isMeta") or row.get("isVisibleInTranscriptOnly") or row.get("isCompactSummary")
                or origin.get("kind") not in (None, "human") or (results and origin.get("kind") != "human")):
                continue
            start(content, ts, uid, "message", row.get("promptId"))
            continue
        if kind == "assistant":
            prose = content if isinstance(content,str) else "\n".join(b["text"] for b in blocks
                        if b.get("type") == "text" and isinstance(b.get("text"),str))
            previous_node = context_nodes.get(parent,parent)
            if uid:
                context_nodes[uid] = uid
            if owner is not None:
                touch(owner, ts)
                if msg.get("model") and msg["model"] != "<synthetic>":
                    owner["model_name"] = msg["model"]
                if prose:
                    add_text(owner, prose, ts, uid, previous_node)
                elif uid:
                    owner.setdefault("messages", []).append(dict(role="assistant", text="", id=uid,
                        timestamp=ts, parent_id=previous_node, visibility="metadata"))
                if msg.get("stop_reason") in {"end_turn", "stop_sequence"}:
                    owner.update(completed_at=ts, completion_evidence=msg["stop_reason"])
            elif prose or uid:
                unassigned_messages.append(dict(role="assistant",text=prose,timestamp=ts,id=uid,
                                                parent_id=previous_node,source_locator=locator))
            for b in blocks:
                if b.get("type") != "tool_use":
                    continue
                cid, tool, args = b.get("id"), b.get("name"), b.get("input") or {}
                if cid and cid in calls:
                    count(audit, "duplicate_tool_call_ids")
                    continue
                step = make_step(tool, args, ts, row.get("cwd") or workspace, cid)
                step.update(start_observed=True, source_locator=locator, parent_message_id=uid)
                if owner is None:
                    unassigned_steps.append(step)
                else:
                    owner["steps"].append(step)
                    if tool == "AskUserQuestion":
                        decision_gate(owner, "question", cid, ts, call_id=cid, locator=locator)
                if cid:
                    calls[cid] = step, owner
                if isinstance(tool, str) and tool.endswith("spawn_task") and isinstance(args, dict):
                    prompt = args.get("prompt")
                    if isinstance(prompt, str) and prompt.strip():
                        digest = _fingerprint(prompt)
                        if owner is not None:
                            spawned.setdefault(digest, []).append((path.stem,row.get("cwd") or workspace,owner,step))
    _set_call_runs(calls, call_declarations, receipt_prompt_ids, audit)
    _preserve_parent_context(turns, unassigned_messages, edges, source_parents, accepted_ids, audit)
    unassigned = {}
    total = audit.setdefault("usage_before_session_dedup", usage())
    for mid, (owner, record) in billed.items():
        models = message_models.get(mid, set())
        record["model_name"] = next(iter(models)) if len(models) == 1 else None
        if len(models) > 1:
            count(audit, "conflicting_models_for_message_id")
        if not record.get("request_not_before") and mid in message_parents:
            cursor, seen_anc = message_parents[mid], set()
            while cursor and cursor not in seen_anc:
                seen_anc.add(cursor)
                pts = row_times.get(cursor)
                if pts and pts <= record["timestamp"]:
                    record["request_not_before"] = pts
                    break
                cursor = edges[cursor][0] if cursor in edges else None
        add_usage(total, record)
        if owner is not None:
            owner["usage_by_message"][mid] = record
            add_usage(owner["usage"], record)
        else:
            count(audit, "usage_messages_before_first_human")
            unassigned[mid] = record
    count(audit, "per_file_distinct_usage_ids", len(billed))
    all_usage_ids.update(billed)
    for turn in turns:
        close_turn(turn)
        if audit.get("invalid_json_lines", 0) != errors_before or not turn.get("completed_at"):
            turn["tool_history_status"] = "partial"
    if not turns:
        count(audit, "sidechain_only_files" if sidechain_found else "no_human_input_files")
        return None
    return dict(session_id=path.stem, client="claude_code", workspace_path=workspace, title=title,
                source_path=str(path), source_sha256=hasher.hexdigest() if records is None else None,
                unattributed_usage_by_message=unassigned, unassigned_steps=unassigned_steps,
                unassigned_messages=unassigned_messages, control_events=controls, started_at=turns[0]["timestamp"],
                ended_at=max(t["ended_at"] for t in turns), turns=turns, run_step_requires_native_id=True)


def parse(home: Path, audit: dict):
    root = home / ".claude" / "projects"
    audit["available"] = root.is_dir()
    files = sorted(root.rglob("*.jsonl"))
    audit["files_discovered"] = len(files)
    sessions, spawned, all_usage_ids = [], {}, set()
    for path in files:
        if "subagents" in path.relative_to(root).parts or path.name.startswith("agent-"):
            count(audit, "subagent_files")
            continue
        count(audit, "main_files")
        session = _parse_file(path, audit, spawned, all_usage_ids)
        if session:
            sessions.append(session)
    audit["distinct_usage_ids_across_files"] = len(all_usage_ids)
    audit["streaming_usage_rows_removed"] = (audit.get("usage_rows", 0) - audit.get("usage_without_message_id", 0)
        - audit.get("incomplete_usage_rows", 0) - audit.get("per_file_distinct_usage_ids", 0))
    for s in sessions:
        turns = s["turns"]
        digest = _fingerprint(turns[0]["user_text"])
        seed = turns[0]
        started = datetime.fromisoformat(seed["timestamp"])
        matches = [(owner,step) for sid,cwd,owner,step in spawned.get(digest, [])
                   if sid != s["session_id"] and cwd == s.get("workspace_path")
                   and step["outcome"] != "error" and not step.get("human_start_offer")
                   and 0 <= (started - datetime.fromisoformat(step["timestamp"])).total_seconds() <= 600]
        if len(matches) == 1:
            # A main-format file can start with a prompt written by spawn_task in another transcript.
            owner,step = matches[0]
            child = {k:seed[k] for k in ("source_locator","timestamp","ended_at","messages",
                      "assistant_text","steps","usage","usage_events") if k in seed}
            child.update(client=s["client"], session_id=s["session_id"], source_path=s["source_path"],
                         parent_call_id=step.get("call_id"), usage_accounting="unreconciled", actor="agent")
            owner.setdefault("delegated_executions", []).append(child)
            turns.pop(0)
            count(audit, "proven_agent_seeded_turns")
            if not turns:
                count(audit, "agent_seed_only_sessions")
                continue
            s["started_at"], s["ended_at"] = turns[0]["timestamp"], max(t["ended_at"] for t in turns)
        yield s
