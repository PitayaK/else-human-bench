"""Resolve the native conversation path independently of statistical ownership."""
import hashlib
from collections import Counter
import json
from datetime import datetime


def _id(values):
    data = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def identity_scope(session):
    return tuple(str(session.get(k) or "") for k in ("account_id", "profile_id", "source_scope"))


def identify(session):
    """Assign observation IDs before deduplication or time-window slicing."""
    frequencies = Counter(t.get("user_message_id") for t in session["turns"])
    for ordinal, turn in enumerate(session["turns"], 1):
        native = turn.get("user_message_id")
        locator = {"client": session["client"], "session_id": session["session_id"], "ordinal": ordinal}
        if native:
            locator["message_id"] = native
        if turn.get("native_turn_id"):
            locator["turn_id"] = turn["native_turn_id"]
        if session.get("source_path"):
            locator["source_path"] = session["source_path"]
        elif session.get("source_paths"):
            locator["source_paths"] = session["source_paths"]
        native_locator = turn.get("source_locator")
        if isinstance(native_locator, dict):
            locator.update(native_locator)
        elif native_locator:
            locator["record"] = native_locator
        turn["source_locator"] = locator
        unique = native and frequencies[native] == 1
        turn["event_id"] = _id([session["client"], identity_scope(session), session["session_id"],
                                native, None if unique else locator.get("source_turn_ordinal", ordinal)])


def _branch_steps(turn):
    return [s for s in turn.get("steps", []) if not s.get("counting_only_branch")]


def submission_time(turn):
    """A queued message can reach the agent after the human already chose."""
    submitted, delivered = turn.get("submitted_at"), turn.get("timestamp")
    if not submitted or submitted == delivered or not delivered:
        return delivered
    if datetime.fromisoformat(submitted.replace("Z", "+00:00")) <= datetime.fromisoformat(delivered.replace("Z", "+00:00")):
        return submitted
    return delivered


def _view(turn):
    return {k: v for k, v in turn.items()
            if k in {"user_text", "user_message_id", "parent_message_id", "parent_status", "answer_parts",
                     "messages", "assistant_text", "timestamp", "ended_at", "completed_at", "native_turn_id",
                     "image_count", "attached_files", "source_locator", "text_status", "tool_history_status",
                     "assistant_visibility", "user_text_status", "assistant_text_status", "completion_evidence",
                     "user_input_kind", "attachment_count", "document_count", "delegated_predecessor",
                     "possible_text_sources", "human_gates", "context_before_messages", "context_before_anchor",
                     "submitted_at", "user_skill_invocations", "text_observed"}}


def remember_view(owner, observed):
    """Attach a fork's own assistant response and receipts; count its human only once."""
    original_view, observed_view = _view(owner), _view(observed)
    own_steps = _branch_steps(owner)
    other_steps = _branch_steps(observed)
    fields = (original_view.keys() | observed_view.keys()) - {"source_locator"}
    if all(original_view.get(k) == observed_view.get(k) for k in fields) and own_steps == other_steps:
        return owner["event_id"]
    view_id = observed["event_id"]
    observed_view["steps"] = other_steps
    owner.setdefault("alternate_views", {})[view_id] = observed_view
    return view_id


def branch_context(sessions, client, session_id, event_id, *, through_message_id=None,
                   include_execution_evidence=False, at_submission=False, owners_by_event=None):
    """Return the evidence path through a human event (including that turn).

    When through_message_id is supplied, end the target turn at that message.
    When include_execution_evidence is true, retain causally completed tool
    outcomes, paths, and payloads for L2/L3 while explicitly distinguishing
    backend-returned receipts from UI-confirmed presentation.
    Explicit parent links exclude siblings. A parent known to be ambiguous or
    missing cuts the path. Output rows are evidence views, not counting units.
    """
    conversation = next(s for s in sessions if (s["client"], s["session_id"]) == (client, session_id))
    owners = owners_by_event
    if owners is None:
        owners = {t["event_id"]: t for s in sessions for t in (*s["turns"], *s.get("context_only_turns", ()))}
    rows = []
    for entry in conversation["context_path"]:
        event = entry["event_id"]
        source = owners[event]
        alternate = source.get("alternate_views", {}).get(entry.get("view_id"))
        row = dict(alternate) if alternate is not None else {**_view(source), "steps": _branch_steps(source)}
        row["event_id"] = event
        # Previous snapshots may still timestamp a queued input at delivery.
        if row.get("submitted_at"):
            row["timestamp"] = submission_time(row)
        rows.append(row)
        if event == event_id:
            break
    else:
        raise KeyError(event_id)

    # Link the selected human to the reply/direct human it actually followed.
    # Multiple assistant alternatives in a turn may have the same human parent.
    by_node = {}
    for i, row in enumerate(rows):
        if row.get("user_message_id"):
            by_node.setdefault(row["user_message_id"], set()).add(i)
        for m in row.get("messages", []):
            if m.get("id"):
                by_node.setdefault(m["id"], set()).add(i)
    index = len(rows) - 1
    selected = []
    cutoff = through_message_id
    decision_time = rows[-1].get("timestamp")
    before = decision_time if at_submission else None
    while index >= 0:
        row = rows[index]
        # A queued request can be delivered behind a later human submission.
        # Stop at a contradictory parent rather than using its future text.
        if (selected and at_submission and decision_time and row.get("timestamp") and
                datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")) >
                datetime.fromisoformat(decision_time.replace("Z", "+00:00"))):
            selected[-1].update(context_status="unresolved_parent", context_gap_reason="parent_submitted_later")
            break
        selected.append(_at_time(_through(row, cutoff), before,
                                 include_execution_evidence=include_execution_evidence,
                                 require_receipt_time=at_submission))
        before = decision_time
        parent = row.get("parent_message_id")
        anchor = row.get("context_before_anchor")
        if anchor:
            status = anchor["status"]
            if status == "root":
                break
            parent = anchor.get("id")
            if not parent:
                selected[-1].update(context_status="unresolved_parent", context_gap_reason=status)
                break
        if parent:
            candidates = {j for j in by_node.get(parent, ()) if j < index}
            if len(candidates) != 1:
                selected[-1]["context_status"] = "unresolved_parent"
                break
            index, cutoff = candidates.pop(), parent
        elif row.get("parent_status") in {"unknown", "ambiguous", "root", "unresolved"}:
            break
        else:
            index -= 1
            cutoff = None
    ordered = list(reversed(selected))
    _attach_run_level_messages(ordered, conversation.get("unassigned_messages", ()))
    return ordered


def _attach_run_level_messages(ordered, unassigned):
    """Surface run-level assistant replies from a shared multi-input run before the next run."""
    if not unassigned or len(ordered) < 2:
        return
    by_run = {}
    for msg in unassigned:
        run = msg.get("native_turn_id")
        ts = msg.get("timestamp")
        if not run or not ts or not msg.get("text"):
            continue
        if msg.get("visibility") in {"internal", "backend", "not_user_visible"}:
            continue
        by_run.setdefault(str(run), []).append(msg)
    if not by_run:
        return
    for i in range(1, len(ordered)):
        prev_row, row = ordered[i - 1], ordered[i]
        prev_run = prev_row.get("native_turn_id")
        cur_run = row.get("native_turn_id")
        if not prev_run or str(prev_run) == str(cur_run or ""):
            continue
        candidates = by_run.get(str(prev_run))
        if not candidates or not row.get("timestamp") or not prev_row.get("timestamp"):
            continue
        submitted = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
        prev_ts = datetime.fromisoformat(prev_row["timestamp"].replace("Z", "+00:00"))
        existing = list(row.get("context_before_messages", ()))
        seen_ids = {m["id"] for m in existing if m.get("id")}
        seen_ids.update(m["id"] for m in prev_row.get("messages", ()) if m.get("id"))
        seen_text = {(m.get("timestamp"), m.get("text")) for m in existing}
        seen_text.update((m.get("timestamp"), m.get("text")) for m in prev_row.get("messages", ()))
        added = []
        for msg in sorted(candidates, key=lambda m: datetime.fromisoformat(m["timestamp"].replace("Z", "+00:00"))):
            mts = datetime.fromisoformat(msg["timestamp"].replace("Z", "+00:00"))
            if not (prev_ts <= mts <= submitted):
                continue
            if (msg.get("id") and msg["id"] in seen_ids) or (msg.get("timestamp"), msg.get("text")) in seen_text:
                continue
            seen_text.add((msg.get("timestamp"), msg.get("text")))
            if msg.get("id"):
                seen_ids.add(msg["id"])
            added.append({**msg, "attribution": "run_level_unassigned"})
        if added:
            row["context_before_messages"] = [*existing, *added]


def _through(row, cutoff):
    messages = row.get("messages", [])
    if cutoff is None:
        children = {}
        for msg in messages:
            if msg.get("id") and msg.get("parent_id"):
                children.setdefault(msg["parent_id"], set()).add(msg["id"])
        if any(len(group) > 1 for group in children.values()):
            return {**row, "messages": [], "assistant_text": "", "steps": [],
                    "reply_path_status": "ambiguous",
                    "candidate_message_ids": [m["id"] for m in messages if m.get("id")]}
        return row
    if cutoff == row.get("user_message_id"):
        return {**row, "messages": [], "assistant_text": "", "steps": []}
    by_id = {m["id"]: m for m in messages if m.get("id")}
    message = by_id.get(cutoff)
    if message is None:
        raise KeyError(cutoff)
    allowed = set()
    while message and message["id"] not in allowed:
        allowed.add(message["id"])
        message = by_id.get(message.get("parent_id"))
    visible = [m for m in messages if m.get("id") in allowed]
    steps = [s for s in row["steps"] if s.get("source_message_id") in allowed or s.get("parent_message_id") in allowed or s.get("call_id") in allowed]
    return {**row, "messages": visible, "steps": steps,
            "assistant_text": "\n".join(m["text"] for m in visible if m.get("role") == "assistant" and m.get("text"))}


def _at_time(row, before, *, include_execution_evidence=False, require_receipt_time=False):
    """Filter evidence to what was causally available by `before`.

    By default, only a receipt positively exposed to the human (`result_visible_at`)
    is retained. When `include_execution_evidence=True`, causally completed tool
    outcomes, paths, and payloads are preserved with explicit `receipt_visibility`
    so L2/L3 can see agent verification receipts without confusing backend return
    for confirmed UI presentation.
    """
    if require_receipt_time and not before:
        return {**row, "steps": [], "messages": [], "assistant_text": "",
                "human_gates": [], "context_before_messages": []}
    bound = datetime.fromisoformat(before.replace("Z", "+00:00")) if before else None

    def later(value):
        return bool(bound and isinstance(value, str) and datetime.fromisoformat(value.replace("Z", "+00:00")) > bound)

    visible = [m for m in row.get("messages", []) if not later(m.get("timestamp"))
               and m.get("visibility") not in {"backend", "not_user_visible", "internal"}]
    steps = []
    for step in row["steps"]:
        if later(step.get("timestamp")):
            continue
        visible_at = step.get("result_visible_at")
        visible_receipt = bool(visible_at and (bound or not require_receipt_time)
                               and not later(visible_at) and not later(step.get("ended_at")))
        pending = step.get("receipt_visibility") == "pending_at_turn_time" or step.get("end_observed") is False
        if visible_receipt and not pending:
            step = {**step, "receipt_visibility": "ui_confirmed"}
        elif (not pending and include_execution_evidence and not later(step.get("ended_at"))
              and (not require_receipt_time or not later(visible_at))
              and (not require_receipt_time or (bound and step.get("ended_at")))):
            has_outcome = step.get("outcome") in {"success", "error"} or "result" in step or "result_ref" in step
            step = {**step, "receipt_visibility": "backend_returned_only" if has_outcome else "unconfirmed"}
        else:
            # Whitelist invocation identity, never future receipt metadata,
            # content-addressed references, error codes or inferred effects.
            step = {k: step[k] for k in ("tool_name", "category", "call_id", "timestamp", "source_locator",
                                         "source_message_id", "parent_message_id") if k in step}
            step.update(outcome="unknown",
                        receipt_visibility="pending_at_turn_time" if include_execution_evidence else "unconfirmed")
        steps.append(step)
    row = {**row, "steps": steps}
    if "human_gates" in row:
        gates = []
        for gate in row["human_gates"]:
            if later(gate.get("requested_at")):
                continue
            if later(gate.get("resolved_at")) or (require_receipt_time and not gate.get("resolved_at")):
                gate = {**gate, "resolved_at": None, "decision": None, "human_resolution": None}
                gate.pop("result_locator", None)
            gates.append(gate)
        row["human_gates"] = gates
    if "context_before_messages" in row:
        # This evidence precedes the target submission and has no statistical owner.
        submitted = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")) if row.get("timestamp") else None
        row["context_before_messages"] = [
            m for m in row["context_before_messages"]
            if submitted and m.get("timestamp") and datetime.fromisoformat(m["timestamp"].replace("Z", "+00:00")) <= submitted
            and not later(m["timestamp"]) and m.get("visibility") not in {"internal", "backend", "not_user_visible"}
        ]
    if row.get("messages"):
        row["messages"] = visible
        row["assistant_text"] = "\n".join(m["text"] for m in visible if m.get("role") == "assistant" and m.get("text"))
    elif later(row.get("ended_at")):
        row["assistant_text"] = ""
        row["reply_time_status"] = "unknown"
    return row
