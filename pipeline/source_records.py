"""Match native observations across snapshots. Container or text equality alone is insufficient."""
import hashlib
import json
import re
from collections import Counter, defaultdict

from .context import identity_scope
from .run_identity import identifier, merge_run_boundary, run_boundary
from .l1_clean import _signature, _merge_native_turn, instant


def _key(turn):
    return (turn.get("timestamp"), _signature(turn), turn.get("image_count", 0),
            tuple(turn.get("attached_files", ())))


def _digest(record):
    hasher = hashlib.sha256()
    for piece in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":")).iterencode(record):
        hasher.update(piece.encode())
    return hasher.hexdigest()


def _evidence(session):
    turns = session["turns"]
    return (bool(session.get("text_observed", True)),
            sum(t.get("usage", {}).get("is_observed", False) for t in turns),
            sum(len(t["steps"]) for t in turns), len(turns),
            sum(len(t["user_text"]) + len(t.get("assistant_text") or "") for t in turns),
            session.get("source_path") or "", _digest(session))


def _matched(original, other):
    if identity_scope(original) != identity_scope(other):
        return [], other["turns"][:]
    same_bytes = any(original.get(k) and original[k] == other.get(k)
                     for k in ("source_sha256", "native_record_sha256"))
    # Some parser protocol fixtures supply record contents directly, with no
    # filesystem store. Equality here includes all fields and events.
    identical = not original.get("source_path") and not other.get("source_path") and (
        original["turns"] == other["turns"])
    same_store = original.get("source_path") and original["source_path"] == other.get("source_path")
    index = defaultdict(list)
    for turn in original["turns"]:
        index[_key(turn)].append(turn)
    shared, tail = [], []
    for turn in other["turns"]:
        candidates = index[_key(turn)]
        for n, previous in enumerate(candidates):
            uid = turn.get("user_message_id")
            global_id = uid and re.fullmatch(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", str(uid))
            native = uid and uid == previous.get("user_message_id") and (same_store or global_id)
            if same_bytes or identical or native:
                shared.append((candidates.pop(n), turn))
                break
        else:
            tail.append(turn)
    return shared, tail


def _usage_rank(measurement):
    return (bool(measurement.get("is_observed")), measurement.get("total_tokens") or 0,
            bool(measurement.get("is_exact_split")), _digest(measurement))


def _merge_call(target, other):
    """Two observations with the same native call ID in a verified mirror."""
    merge_run_boundary(target, other)
    final = {s.get("outcome") for s in (target, other)} & {"success", "error"}
    if len(final) == 2 or target.get("mirror_outcome_conflict") or other.get("mirror_outcome_conflict"):
        target.update(outcome="unknown", is_error=False, mirror_outcome_conflict=True)
    elif final and target.get("outcome") not in final:
        for field in ("outcome", "is_error", "result", "result_ref", "result_locator", "ended_at", "end_observed"):
            if field in other:
                target[field] = other[field]


def _mirror_call_coverage(session):
    by_run = defaultdict(set)
    complete = defaultdict(list)
    inputs = defaultdict(Counter)
    loose = set()
    for turn in session["turns"]:
        run, _ = run_boundary(turn)
        if run is not None:
            complete[run].append(turn.get("run_tool_history_status", turn.get("tool_history_status")) == "complete")
            inputs[run][turn.get("user_message_id"), _key(turn)] += 1
        for step in turn["steps"]:
            cid = identifier(step.get("call_id"))
            if cid is not None:
                by_run[run_boundary(step)[0] or run].add(cid)
    for step in session.get("unassigned_steps", []):
        cid = identifier(step.get("call_id"))
        run, _ = run_boundary(step)
        if cid is not None:
            by_run[run].add(cid)
            if run is not None:
                loose.add((run, cid))
    return by_run, {run for run, states in complete.items() if all(states)}, loose, inputs


def _merge_unassigned(keeper, other, incomplete):
    assigned = defaultdict(list)
    for turn in keeper["turns"]:
        for step in turn["steps"]:
            cid = identifier(step.get("call_id"))
            if cid is not None:
                assigned[cid].append((step, turn))
    unassigned, kept_by_id = [], {}
    drop = defaultdict(set)
    for cid, records in list(assigned.items()):
        if len(records) < 2:
            continue
        target, first = records[0]
        for alt, turn in records[1:]:
            _merge_call(target, alt)
            drop[id(turn)].add(id(alt))
        if all(turn is first for _, turn in records):
            assigned[cid] = records[:1]
            continue
        # Independent snapshots attach this ID to different inputs. Preserve one
        # session-level call, retaining run ownership only when its edges agree.
        owners = {run_boundary(turn)[0] for _, turn in records}
        observed, conflict = run_boundary(target)
        if conflict or len(owners) != 1 or (observed and observed not in owners):
            target["run_boundary_conflict"] = True
            incomplete.update(owners)
        elif not observed and not keeper.get("run_step_requires_native_id") and None not in owners:
            target["run_boundary"] = {"id": next(iter(owners)), "basis":"same_run_in_all_mirror_placements"}
        target["mirror_turn_owner_conflict"] = True
        drop[id(first)].add(id(target))
        for _, turn in records:
            turn["tool_history_status"] = "partial"
        unassigned.append(target)
        kept_by_id[cid] = target
        del assigned[cid]
    for turn in keeper["turns"]:
        if removed := drop.get(id(turn)):
            turn["steps"] = [s for s in turn["steps"] if id(s) not in removed]
    loose = keeper.get("unassigned_steps", [])
    for pos, step in enumerate([*loose, *other.get("unassigned_steps", [])]):
        cid = identifier(step.get("call_id"))
        if cid is None:
            if pos < len(loose):
                unassigned.append(step)
            else:
                # An extra copy without an identity may repeat one of the keeper's records.
                keeper.setdefault("unverified_mirror_steps", []).append(step)
                incomplete.add(run_boundary(step)[0])
            continue
        if cid in assigned:
            for target, turn in assigned[cid]:
                _merge_call(target, step)
                observed, conflict = run_boundary(target)
                owner = run_boundary(turn)[0]
                if conflict or (observed and owner and observed != owner):
                    target["run_boundary_conflict"] = True
                    incomplete.update((observed, owner))
        elif cid in kept_by_id:
            target = kept_by_id[cid]
            runs = (run_boundary(target)[0], run_boundary(step)[0])
            _merge_call(target, step)
            if target.get("run_boundary_conflict"):
                incomplete.update(runs)
        else:
            kept_by_id[cid] = step
            unassigned.append(step)
    if unassigned or loose or other.get("unassigned_steps"):
        keeper["unassigned_steps"] = unassigned
    for turn in keeper["turns"]:
        if None in incomplete or run_boundary(turn)[0] in incomplete:
            turn["run_tool_history_status"] = "partial"


def _merge_claude_project(keeper, other):
    contexts = [s.get("claude_project_context", {}) for s in (keeper, other)]
    states = {c.get("membership", "unknown") for c in contexts} - {"unknown"}
    bindings = {s.get("_claude_project_binding") for s, c in zip((keeper, other), contexts)
                if c.get("membership") == "confirmed"}
    if len(states) > 1 or "conflicting" in states or len(bindings) > 1:
        membership = "conflicting"
    else:
        membership = next(iter(states), "unknown")
    keeper["claude_project_context"] = {
        "membership": membership,
        "instructions": ("present_without_decision_time" if
                         any(c.get("instructions") == "present_without_decision_time" for c in contexts)
                         else "not_observed"),
    }
    keeper["_claude_project_binding"] = next(iter(bindings)) if membership == "confirmed" else None


def _combine(keeper, other, shared, tail):
    if keeper["client"] == "claude_chat":
        _merge_claude_project(keeper, other)
    conflicts = 0
    incomplete = set()
    has_loose = bool(keeper.get("unassigned_steps") or other.get("unassigned_steps"))
    if has_loose:
        left, right = _mirror_call_coverage(keeper), _mirror_call_coverage(other)
        for (calls, complete, loose, inputs), (opposite, claimed, _, opposite_inputs) in ((left, right), (right, left)):
            for run, cid in loose:
                if run in claimed and cid not in opposite[run]:
                    # The opposite complete view omits a known call. The union is exact
                    # only if an independently complete view accounts for all known IDs.
                    if (run not in complete or not opposite[run] <= calls[run]
                            or not opposite_inputs[run] <= inputs[run]):
                        incomplete.add(run)
    if other.get("run_step_requires_native_id"):
        keeper["run_step_requires_native_id"] = True
    for old, new in shared:
        _merge_native_turn(old, new)
        if not merge_run_boundary(old, new):
            old["autonomy_boundary_status"] = "conflicting_native_records"
        for gate in new.get("human_gates", []):
            gates = old.setdefault("human_gates", [])
            other_gate = next((g for g in gates if gate.get("id") and g.get("id") == gate["id"]
                               and g.get("kind") == gate.get("kind")), None)
            if other_gate is None:
                if gate not in gates:
                    gates.append(gate.copy())
                continue
            for field in ("requested_at", "resolved_at", "decision", "human_resolution", "resolution_actor",
                          "requires_human", "result_locator"):
                value = gate.get(field)
                if value is None:
                    continue
                if other_gate.get(field) is None:
                    other_gate[field] = value
                elif field != "result_locator" and other_gate[field] != value:
                    old["autonomy_boundary_status"] = "conflicting_native_records"
        old_usage, new_usage = old.get("usage", {}), new.get("usage", {})
        if new_usage.get("is_observed") and new_usage != old_usage:
            if old_usage.get("is_observed"):
                conflicts += 1
                alternatives = old.setdefault("mirror_usage_observations", [])
                for value in (old_usage, new_usage):
                    if value not in alternatives:
                        alternatives.append(value)
                alternatives.sort(key=_usage_rank)
            if _usage_rank(new_usage) > _usage_rank(old_usage):
                old["usage"] = new_usage
                if "usage_events" in new:
                    old["usage_events"] = new["usage_events"]
                else:
                    old.pop("usage_events", None)
    keeper["turns"].extend(tail)
    _merge_unassigned(keeper, other, incomplete)
    for field in ("window_partial_native_runs", "dedup_partial_native_runs"):
        if other.get(field):
            values = [*keeper.get(field, ()), *other[field]]
            keeper[field] = sorted({run for value in values if (run := identifier(value)) is not None})
    for mid, record in other.get("unattributed_usage_by_message", {}).items():
        dest = keeper.setdefault("unattributed_usage_by_message", {})
        if mid not in dest or _usage_rank(record) > _usage_rank(dest[mid]):
            dest[mid] = record
    return conflicts


def mirrors(records):
    groups = defaultdict(list)
    for s in records:
        groups[(s["client"], s["session_id"], s.get("time_status") == "undated")].append(s)
    result, decisions = [], []
    for (client, sid, undated), group in sorted(groups.items()):
        if len(group) == 1:
            result.extend(group)
            continue
        keepers = []
        for session in sorted(group, key=_evidence, reverse=True):
            if not keepers:
                keepers.append(session)
                continue
            matches = [(_matched(k, session), k) for k in keepers]
            (shared, tail), keeper = max(matches, key=lambda pair: len(pair[0][0]))
            conflicts = 0
            if shared:
                conflicts = _combine(keeper, session, shared, tail)
                action = "merged_native_snapshot"
            else:
                session["native_session_id"] = sid
                session["session_id"] = f"{sid}~{_digest(session)[:16]}"
                keepers.append(session)
                action = "same_id_without_shared_events"
            decisions.append(dict(client=client, native_session_id=sid, source_path=session.get("source_path"),
                                  action=action, shared_turns=len(shared), unique_turns=len(tail),
                                  conflicting_usage_snapshots=conflicts))
        for keeper in keepers:
            if not undated and all(t.get("timestamp") for t in keeper["turns"]):
                keeper["turns"].sort(key=lambda t: instant(t["timestamp"]))
                keeper["started_at"] = keeper["turns"][0]["timestamp"]
                keeper["ended_at"] = max((t.get("ended_at") or t["timestamp"] for t in keeper["turns"]), key=instant)
        result.extend(keepers)
    for session in result:
        session.pop("_claude_project_binding", None)
    return result, decisions
