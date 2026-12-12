"""Turn ownership, duplicate evidence, windowing and CanonicalSession construction."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import PurePath
import re
import shlex
import unicodedata

from parsers.common import usage
from .context import identify, identity_scope, remember_view, submission_time
from .run_identity import identifier, merge_run_boundary, run_boundary


def instant(value):
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc)
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _signature(turn):
    text = " ".join(unicodedata.normalize("NFKC", turn.get("user_text", "")).split())
    if not text:
        return None
    attachment_hint = (turn.get("image_count", 0), tuple(turn.get("attached_files", [])))
    return _digest(text + repr(attachment_hint))


def _rank(session):
    turns = session["turns"]
    return (bool(session.get("imported_from_id")), bool(session.get("forked_from_id")),
            not any(t.get("usage", {}).get("is_exact_split") for t in turns),
            -len(turns), -sum(len(t["steps"]) for t in turns),
            session["started_at"], session["client"], session["session_id"])


def _sum_messages(records):
    fields = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")
    return usage(**{k: sum(r[k] for r in records) for k in fields})


def _merge_call(target, other):
    """Two observations with the same native call ID in a verified mirror."""
    merge_run_boundary(target, other)
    final = {s.get("outcome") for s in (target, other)} & {"success", "error"}
    if len(final) == 2 or target.get("mirror_outcome_conflict") or other.get("mirror_outcome_conflict"):
        target.update(outcome="unknown", is_error=False, mirror_outcome_conflict=True)
    elif final and target.get("outcome") not in final:
        # A launch acknowledgement can have its own time and payload. Neither
        # proves that the newly recovered result had arrived by that same time.
        target.update(outcome=other["outcome"], is_error=other["outcome"] == "error")
        for field in ("result", "result_ref", "result_locator", "ended_at", "end_observed",
                      "result_visible_at", "receipt_visibility"):
            if field in other:
                target[field] = other[field]
            else:
                target.pop(field, None)
        if other.get("wrapper_evidence") == "inner_exit_code":
            for field in ("wrapper_evidence", "is_write", "target_paths", "read_paths", "write_paths", "invoked_paths"):
                if field in other:
                    target[field] = other[field]


def _merge_native_turn(original, other, *, branch=False):
    """Merge observed execution once; retain a separate semantic branch view."""
    known = {s.get("call_id"): s for s in original["steps"] if s.get("call_id")}
    for step in other["steps"]:
        call_id = step.get("call_id")
        if not call_id:
            continue
        if call_id not in known:
            added = dict(step, counting_only_branch=other["event_id"]) if branch else step
            original["steps"].append(added)
            known[call_id] = added
        elif not branch:
            _merge_call(known[call_id], step)
    if other.get("usage_by_message"):
        messages = original.setdefault("usage_by_message", {})
        for mid, record in other["usage_by_message"].items():
            if mid not in messages or record["total_tokens"] > messages[mid]["total_tokens"]:
                messages[mid] = record


def _native_key(session, turn):
    uid = turn.get("user_message_id")
    if not uid or not re.fullmatch(r"[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", str(uid)):
        return None
    return (session["client"], identity_scope(session), uid, _signature(turn),
            turn.get("image_count", 0), tuple(turn.get("attached_files", [])))


def _lineage_matches(session, original, same_file):
    """Map explicitly related imported/forked observations to individual events."""
    candidates = {}
    cursor = 0
    imported = bool(session.get("imported_from_id"))
    for i, turn in enumerate(session["turns"]):
        if cursor >= len(original):
            if imported and same_file and turn.get("is_imported_replay") is True:
                candidates[i] = (None, "registered_import_verified_source")
                continue
            if not imported:
                break
        sig, uid = _signature(turn), turn.get("user_message_id")
        replay = turn.get("is_imported_replay")
        if imported:
            if replay is False:
                continue
            if replay is None and session.get("imported_at") and instant(turn["timestamp"]) > instant(session["imported_at"]):
                continue
            # Verified import records may translate attachments or prompt wrappers.
            # Match the original ID or text when possible; for opaque transformed
            # replays use the registry-verified source and source-order ordinal.
            match = next((j for j in range(cursor, len(original))
                          if (uid and uid == original[j].get("user_message_id"))
                          or (sig and sig == _signature(original[j]))), None)
            if match is None:
                if same_file and replay:
                    candidates[i] = (None, "registered_import_verified_source")
                continue
            reason = "registered_import_verified_source" if same_file and replay else "registered_import_content_match"
        else:
            prev = original[cursor]
            if uid and prev.get("user_message_id") and uid != prev["user_message_id"]:
                break
            if not ((uid and uid == prev.get("user_message_id")) or
                    (sig and sig == _signature(prev) and turn["timestamp"] == prev["timestamp"])):
                break
            match, reason = cursor, "declared_fork_prefix"
        candidates[i] = (original[match], reason)
        cursor = match + 1
    return candidates


def _deduplicate(candidates, audit, eligible):
    host_originals = {(s["session_id"], s["source_sha256"]) for s in candidates
                      if s.get("source_format") == "qwen_work_legacy_jsonl" and s.get("source_sha256")}
    for s in candidates:
        if (s["client"] == "claude_code" and (s["session_id"], s.get("source_sha256")) in host_originals
                and PurePath(s.get("source_path") or "").parent.name in {"qwenworkcn", "qwenworkcn-db"}):
            s.update(imported_from_id=s["session_id"], imported_from_client="qwen_work",
                     import_source_sha256=s["source_sha256"])
            for t in s["turns"]:
                t["is_imported_replay"] = True
    by_id = {(s["client"], s["session_id"]): s for s in candidates}
    observations = {}
    owners = {}
    native = {}
    first_inputs = defaultdict(list)
    winners, decisions, suspects = [], [], []
    pending = sorted(candidates, key=_rank)
    while pending:
        remaining = {(s["client"], s["session_id"]) for s in pending}
        index = next((i for i, s in enumerate(pending)
                      if (s["client"], s.get("forked_from_id")) not in remaining
                      and (s.get("imported_from_client", "claude_code"), s.get("imported_from_id")) not in remaining), 0)
        session = pending.pop(index)
        sid, client = session["session_id"], session["client"]
        source_key = ((session.get("imported_from_client", "claude_code"), session["imported_from_id"])
                      if session.get("imported_from_id") else (client, session.get("forked_from_id")))
        source = by_id.get(source_key)
        original = observations.get(source_key, [])
        same_file = bool(source and session.get("import_source_sha256") and
                         session["import_source_sha256"] == source.get("source_sha256"))
        matched = _lineage_matches(session, original, same_file) if original else {}
        needs_import_context = bool(session.get("imported_from_id")) and len(matched) < len(session["turns"])
        turns = session["turns"]
        observations[(client, sid)] = turns
        retained, shared = [], []
        path = []
        for i, turn in enumerate(turns):
            native_key = _native_key(session, turn)
            possible = matched.get(i)
            if not possible and native_key in native:
                prior_turn = native[native_key]
                if prior_turn["source_locator"]["session_id"] != sid:
                    possible = (prior_turn, "native_human_message_id")
            if possible:
                observation, reason = possible
                if observation is None:
                    # The converter explicitly marks this as replay of a verified
                    # source. That proves it isn't a new submission here, but not
                    # which individual original row it represents.
                    shared.append(({"source_locator": {"session_id": source_key[1]}}, reason, turn))
                    session.setdefault("unmapped_import_replays", []).append({
                        "source_locator": turn["source_locator"], "source_session_id": source_key[1],
                        "event_id": turn["event_id"], "user_text": turn["user_text"],
                        "timestamp": turn["timestamp"], "messages": turn.get("messages", [])})
                    continue
                owner = owners[observation["event_id"]]
                if reason.startswith("registered_import"):
                    # A converted import may have distinct assistant IDs or
                    # redacted fields. Its human continuation saw the conversion.
                    view = remember_view(owner, turn) if needs_import_context else owner["event_id"]
                else:
                    view = remember_view(owner, turn)
                    _merge_native_turn(owner, turn, branch=True)
                shared.append((owner, reason, turn))
            else:
                owner, view = turn, turn["event_id"]
                retained.append(turn)
            owners[turn["event_id"]] = owner
            if native_key:
                native.setdefault(native_key, turn)
            path.append(dict(event_id=owner["event_id"], view_id=view))
        if session.get("forked_from_id") and not shared and source:
            pid = turns[0].get("parent_message_id")
            ancestor = next((j for j, t in enumerate(original) if pid and
                             (t.get("user_message_id") == pid or
                              any(m.get("id") == pid for m in t.get("messages", [])))), None)
            if ancestor is not None:
                parent_path = source["context_path"]
                inherited_count = len(parent_path) - len(original)
                path = parent_path[:inherited_count + ancestor + 1] + path
            else:
                session["context_origin_status"] = "unresolved_fork_point"
        session["context_path"] = path
        first = _signature(turns[0])
        if first and not shared:
            key = (session.get("workspace_path"), first)
            # Only an audit candidate. Text and time never establish identity.
            for othersid, otherclient, otherturns in first_inputs[key]:
                count = 0
                for left, right in zip(turns, otherturns):
                    if not _signature(left) or _signature(left) != _signature(right):
                        break
                    count += 1
                if count >= 2:
                    suspects.append(dict(client=client, session_id=sid, other_client=otherclient,
                                         other_session_id=othersid, matching_prompts=count))
            first_inputs[key].append((sid, client, turns))
        if shared:
            owner_counts = Counter(t["source_locator"]["session_id"] for t, _, _ in shared)
            full = not retained
            decisions.append(dict(client=client, session_id=sid,
                                  dedup_status="duplicate_of:" + owner_counts.most_common(1)[0][0] if full else "kept",
                                  action="duplicate" if full else "kept_unique_tail",
                                  evidence=dict(Counter(reason for _, reason, _ in shared)),
                                  shared_turns=len(shared), shared_turns_in_window=sum(eligible(t) for _, _, t in shared),
                                  unique_turns=len(retained), owners=dict(owner_counts), first_human_fingerprint=first))
            if session.get("unmapped_import_replays"):
                decisions[-1]["unmapped_replay_count"] = len(session["unmapped_import_replays"])
                decisions[-1]["unmapped_replay_locators"] = [r["source_locator"] for r in session["unmapped_import_replays"]]
            if full:
                continue
            removed_runs = {run_boundary(turn)[0] for _, _, turn in shared}
            retained_runs = {run for turn in retained if (run := run_boundary(turn)[0]) is not None}
            clipped = retained_runs & removed_runs
            if clipped:
                clipped.update(run for value in session.get("dedup_partial_native_runs", []) if (run := identifier(value)) is not None)
                session["dedup_partial_native_runs"] = sorted(clipped)
            for field in ("unallocated_usage", "unallocated_usage_events", "usage_events", "usage"):
                session.pop(field, None)
            session["turns"] = retained
        winners.append(session)
    audit["dedup_decisions"] = decisions
    audit["possible_content_duplicates_retained"] = suspects
    return winners


def _link_offered_text(sessions):
    """An offered string can precede a submission; equality cannot prove a click."""
    offers = defaultdict(list)
    for session in sessions:
        workspace = session.get("workspace_path")
        if not workspace:
            continue
        scope = (session["client"], identity_scope(session), os.path.normpath(workspace))
        for turn in session["turns"]:
            for step in turn["steps"]:
                if not step.get("human_start_offer") or not step.get("call_id"):
                    continue
                args = step.get("arguments")
                prompt = args.get("prompt") if isinstance(args, dict) else None
                when = step.get("ended_at")
                if isinstance(prompt, str) and prompt and when:
                    offers[scope, prompt].append((instant(when), {
                        "client": session["client"], "session_id": session["session_id"],
                        "event_id": turn["event_id"], "call_id": step["call_id"],
                        "timestamp": when, "evidence": "identical_earlier_offered_prompt",
                        "selection_observed": False}))
    for session in sessions:
        workspace = session.get("workspace_path")
        if not workspace:
            continue
        scope = (session["client"], identity_scope(session), os.path.normpath(workspace))
        for turn in session["turns"]:
            if not turn.get("timestamp"):
                continue
            refs = [ref for when, ref in offers.get((scope, turn["user_text"]), ())
                    if ref["session_id"] != session["session_id"] and when <= instant(turn["timestamp"])]
            if refs:
                turn["possible_text_sources"] = sorted(refs, key=lambda r:(r["timestamp"],r["event_id"],r["call_id"]))


def _original_usage(candidates):
    # Snapshot source evidence before shared histories are trimmed.
    best = {}
    for session in candidates:
        groups = [session.get("unattributed_usage_by_message", {})]
        groups.extend(t.get("usage_by_message", {}) for t in session["turns"])
        for group in groups:
            for mid, record in group.items():
                key = identity_scope(session), mid
                old = best.get(key)
                if old is None or record["total_tokens"] > old["total_tokens"] or (
                        record["total_tokens"] == old["total_tokens"] and
                        json.dumps(record, sort_keys=True) > json.dumps(old, sort_keys=True)):
                    best[key] = record
    return best


def _message_ownership(sessions, best, audit):
    """Charge each native Claude message once, including observed prefixes without a user owner."""
    owners = {}
    for session in sessions:
        for turn in session["turns"]:
            messages = turn.pop("usage_by_message", None)
            if messages is None:
                continue
            keys = [(identity_scope(session), mid) for mid in messages]
            selected = [best[key] for key in keys if key not in owners]
            owners.update(dict.fromkeys(keys, session["session_id"]))
            if messages:
                turn["usage"] = _sum_messages(selected)
                turn["usage_events"] = selected
    for session in sessions:
        extra = session.pop("unattributed_usage_by_message", {})
        keys = [(identity_scope(session), mid) for mid in extra]
        selected = [best[key] for key in keys if key not in owners]
        owners.update(dict.fromkeys(keys, session["session_id"]))
        if selected:
            session["unallocated_usage"] = _sum_messages(selected)
            session["unallocated_usage_events"] = selected
    audit["claude_usage_ids_before_fork_dedup"] = len(best)
    audit["claude_usage_ids_owned"] = len(owners)
    unowned = best.keys() - owners.keys()
    audit["claude_usage_ids_without_retained_owner"] = len(unowned)
    audit["claude_tokens_without_retained_owner"] = sum(best[key]["total_tokens"] for key in unowned)


_HEARTBEAT = re.compile(
    r"Use the terminal tool to run sleep [0-9]+\. After it finishes, reply only OK\."
    r"|Run the shell command sleep [0-9]+, then reply with exactly OK\."
    r"|Memory recovery scheduler heartbeat\. Do not use tools\. Reply only: OK", re.I)
_CONTROL = {"updateplan", "todowrite", "todoread", "askuserquestion", "requestuserinput",
            "requestuserinputasync", "enterplanmode", "exitplanmode", "sleep", "wait", "waitagent",
            "todolist", "creategoal", "getgoal", "updategoal", "listagents"}


def _launches(command):
    """Parse only direct shell simple-command argv; quoted mentions are not launches."""
    if not command or not re.search(r"\b(?:codex|kimi)\b", command):
        return
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
        lexer.whitespace_split = True
        lexer.commenters = "#"
        words = list(lexer)
    except ValueError:
        return
    groups, argv = [], []
    for word in words:
        if word in {"&&", ";", "||", "|", "&"}:
            groups.append(argv)
            argv = []
        else:
            argv.append(word)
    groups.append(argv)
    for argv in groups:
        while argv and (re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*=.*", argv[0], re.S) or argv[0] == "env"):
            argv = argv[1:]
        if len(argv) < 3:
            continue
        program = os.path.basename(argv[0])
        if program == "codex" and argv[1] == "exec" and not argv[-1].startswith("-"):
            yield "codex", argv[-1]
        elif program == "kimi":
            for i, arg in enumerate(argv[1:], 1):
                if arg in {"-p", "--prompt"} and i + 1 < len(argv):
                    yield "kimi_code", argv[i + 1]
                elif arg.startswith("--prompt="):
                    yield "kimi_code", arg[len("--prompt="):]


def _background(candidates):
    launches = defaultdict(list)
    for s in candidates:
        for turn in s["turns"]:
            for step in turn["steps"]:
                for target, prompt in _launches(step.get("command")):
                    ts = step.get("timestamp") or turn.get("timestamp")
                    if ts and len(prompt.strip()) >= 16:
                        launches[target, prompt.strip()].append((s, turn, step, instant(ts)))
    # Require prompt and parent launch to be adjacent in real time. A later
    # manual submission of the same prompt is not proof of a child process.
    launch_window_seconds = 60
    matches, unique_children = {}, Counter()
    for s in candidates:
        first = s["turns"][0]
        if not first.get("timestamp") or (s["client"] == "codex" and not s.get("headless_exec")):
            continue
        at = instant(first["timestamp"])
        options = []
        for entry in launches[s["client"], first["user_text"].strip()]:
            if entry[0] is s or not 0 <= (at - entry[3]).total_seconds() <= launch_window_seconds:
                continue
            step = entry[2]
            # A command can launch and identify a real child, then exit with an
            # error. Its matching native UUID is stronger than shell exit status.
            receipt_links_child = (len(s["session_id"]) >= 24 and s["session_id"] in
                                    json.dumps(step.get("result"), ensure_ascii=False))
            if step.get("outcome") == "success" or receipt_links_child:
                options.append(entry)
        if len(options) == 1:
            matches[id(s)] = options[0]
            unique_children[id(options[0][2])] += 1
    ignored, kept = [], []
    for s in candidates:
        turns = s["turns"]
        removed = []
        launch = matches.get(id(s))
        if launch and unique_children[id(launch[2])] == 1:
            parent_session, parent_turn, call, _ = launch
            machine = turns[0]
            # Preserve native execution and billing evidence. Child usage can be
            # inclusive in the caller's receipt; no unproven addition to its usage.
            execution = {k: machine[k] for k in ("timestamp", "submitted_at", "ended_at", "completed_at",
                         "completion_evidence", "user_text", "messages", "assistant_text", "steps",
                         "usage", "usage_events", "native_turn_id", "model_intervals", "execution_intervals",
                         "pause_intervals", "human_gates", "control_events", "tool_history_status",
                         "autonomy_boundary_status") if k in machine}
            execution.update(client=s["client"], session_id=s["session_id"], source_path=s.get("source_path"),
                             parent_call_id=call.get("call_id"), source_locator=machine.get("source_locator"),
                             usage_accounting="unreconciled", actor="agent", event_id=machine["event_id"])
            parent_turn.setdefault("delegated_executions", []).append(execution)
            removed.append(machine)
            ignored.append(dict(client=s["client"], session_id=s["session_id"], reason="parent_agent_exec_invocation",
                                removed_turns=1, retained_human_tail=len(turns)-1,
                                parent_client=parent_session["client"], parent_session_id=parent_session["session_id"],
                                parent_event_id=parent_turn["event_id"], child_event_id=machine["event_id"],
                                parent_call_id=call.get("call_id"), parent_outcome=call["outcome"],
                                launch_delay_seconds=round((instant(machine["timestamp"]) - launch[3]).total_seconds(), 6),
                                observed_child_tokens=(machine.get("usage") or {}).get("total_tokens")))
        if s.get("headless_exec"):
            heartbeats = [t for t in turns if (not removed or t is not removed[0]) and
                          _HEARTBEAT.fullmatch(t["user_text"].strip())]
            if heartbeats:
                removed.extend(heartbeats)
                ignored.append(dict(client=s["client"], session_id=s["session_id"],
                                    reason="scripted_heartbeat" if len(removed)==len(turns) else "removed_heartbeat_turns_kept_human_tail",
                                    removed_turns=len(heartbeats)))
        if removed:
            removed_ids = {id(t) for t in removed}
            s["turns"] = [t for t in turns if id(t) not in removed_ids]
            for key in ("usage", "usage_events", "unallocated_usage", "unallocated_usage_events"):
                if key in s:
                    value = s.pop(key)
                    if launch:
                        execution["child_session_" + key] = value
            if s["turns"] and launch:
                first_human = s["turns"][0]
                first_human["delegated_predecessor"] = dict(client=parent_session["client"],
                        event_id=parent_turn["event_id"], machine_event_id=machine["event_id"])
        if s["turns"]:
            kept.append(s)
    return kept, ignored


def _summary(s, home):
    turns = s["turns"]
    for i, t in enumerate(turns, 1):
        t["turn_index"] = i
        t["steps"].sort(key=lambda step: instant(step.get("timestamp") or t["timestamp"]))
    path = s.get("workspace_path") or ""
    if path == "~":
        path = os.fspath(home)
    elif path.startswith("~/"):
        path = os.path.join(home, path[2:])
    path = os.path.normpath(path) if path else ""
    steps = [step for t in turns for step in t["steps"]] + list(s.get("unassigned_steps", []))
    # A pending or failed tool was still called; only an observed write can alone
    # qualify a one-turn session. A session without any tool call is always retained.
    wrote = any(step.get("is_write") and step.get("outcome") == "success" for step in steps)
    for step in steps:
        name = step["tool_name"].rsplit(".", 1)[-1].lower().replace("_", "")
        step["is_control_only"] = name in _CONTROL
    substantive = (len(turns) >= 2 and any(not step["is_control_only"] for step in steps)) or (len(turns) == 1 and (len(steps) >= 3 or wrote))
    s.pop("_claude_project_binding", None)
    s.update(schema_version=2, source_home=os.fspath(home), workspace_path=path, workspace_id=_digest(path)[:20] if path else None,
             started_at=min((t["timestamp"] for t in turns), key=instant),
             ended_at=max((t.get("ended_at") or t["timestamp"] for t in turns), key=instant),
             dedup_status="kept", is_system_noise=False, noise_reason=None,
             human_turn_count=len(turns), tool_active_turn_count=sum(bool(t["steps"]) for t in turns),
             total_steps=len(steps), error_steps=sum(bool(step["is_error"]) for step in steps),
             has_substantive_execution=substantive)
    return s


def clean(candidates, *, home, since, until=None):
    """Mutates private parser records, returning kept standard sessions and an audit."""
    candidates = [s for s in candidates if s.get("turns") and not s.get("is_system_noise")]
    for session in candidates:
        # Use the human submission clock for windowing, activity and evidence.
        # Keep the queue delivery clock as source evidence for native runs.
        for turn in session["turns"]:
            submitted = submission_time(turn)
            if submitted and submitted != turn["timestamp"]:
                turn["delivered_at"] = turn["timestamp"]
                turn["timestamp"] = submitted
                if turn.get("ended_at") and turn.get("duration_sec") is not None:
                    turn["duration_sec"] = (instant(turn["ended_at"]) - instant(submitted)).total_seconds()
        identify(session)
    candidates, background = _background(candidates)
    def counts(rows):
        return dict(sorted(Counter(s["client"] for s in rows).items()))
    def eligible(t):
        if not t.get("timestamp"):
            return False
        when = instant(t["timestamp"])
        return since <= when and (until is None or when < until)
    pre_window = [s for s in candidates if any(eligible(t) for t in s["turns"])]
    audit = {"background_decisions": background, "candidate_human_sessions_by_client": counts(pre_window),
             "candidate_multi_turn_sessions_by_client": counts(
                 s for s in pre_window if sum(eligible(t) for t in s["turns"]) >= 2)}
    audit["candidate_human_turns_in_window"] = sum(eligible(t) for s in pre_window for t in s["turns"])
    best = _original_usage(candidates)
    kept = _deduplicate(candidates, audit, eligible)
    _link_offered_text(kept)
    _message_ownership(kept, best, audit)
    audit["human_sessions_outside_window_by_client"] = counts(s for s in kept if not any(eligible(t) for t in s["turns"]))
    all_turns = {t["event_id"]: t for s in kept for t in s["turns"]}
    retained_ids = {key for key, t in all_turns.items() if eligible(t)}
    emitted = set(retained_ids)
    result = []
    for session in kept:
        turns = [t for t in session["turns"] if eligible(t)]
        if not turns:
            continue
        if len(turns) < len(session["turns"]):
            visible_runs = {key for t in turns if (key := run_boundary(t)[0]) is not None}
            cut_runs = {run_boundary(t)[0] for t in session["turns"] if not eligible(t)}
            cut_runs.update(run_boundary(step)[0] for step in session.get("unassigned_steps", []))
            incomplete = visible_runs.intersection(cut_runs) | set(session.get("window_partial_native_runs", []))
            if incomplete:
                session["window_partial_native_runs"] = sorted(incomplete, key=str)
            if session.get("unassigned_steps"):
                session["window_unplaced_steps"] = session.pop("unassigned_steps")
                audit["window_unplaced_steps"] = audit.get("window_unplaced_steps", 0) + len(session["window_unplaced_steps"])
            session.pop("usage_events", None)
            session.pop("unallocated_usage_events", None)
            for name in ("usage", "unallocated_usage"):
                if record := session.pop(name, None):
                    audit["unallocatable_window_tokens"] = audit.get("unallocatable_window_tokens", 0) + (record.get("total_tokens") or 0)
        session["turns"] = turns
        own_ids = {t["event_id"] for t in turns}
        end = max(i for i, entry in enumerate(session["context_path"]) if entry["event_id"] in own_ids)
        session["context_path"] = session["context_path"][:end+1]
        for entry in session["context_path"]:
            key = entry["event_id"]
            if key not in emitted:
                session.setdefault("context_only_turns", []).append(all_turns[key])
                emitted.add(key)
        result.append(_summary(session, home))
    result.sort(key=lambda s: (instant(s["started_at"]), s["client"], s["session_id"]))
    audit["kept_human_sessions_by_client"] = counts(result)
    return result, audit
