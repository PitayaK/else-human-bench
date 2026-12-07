"""Observed execution per native run. Run ownership need not imply ownership by one input."""
from collections import Counter, defaultdict
from typing import NamedTuple

from pipeline.run_identity import identifier, run_boundary

from .activity import distribution
from .evidence import is_execution
from .facts import ratio


class CallObservation(NamedTuple):
    run: str | None
    owner: int | None
    conflicting: bool
    possible_runs: set
    open_scope: bool


def _session_runs(session, coverage):
    """Use the counting view. Alternate branch views and child telemetry are not new calls."""
    groups = defaultdict(list)
    calls = defaultdict(list)
    unplaced_inputs = 0
    session_scope = identifier(session.get("native_session_id") or session["session_id"])
    coverage["sessions"] += 1

    def observe(steps, owner_run=None, owner=None, uncertain_boundary=False):
        for step in steps:
            if not is_execution(step):
                coverage["excluded_control_or_injected_records"] += 1
                continue
            coverage["execution_call_records"] += 1
            native, native_conflict = run_boundary(step)
            conflict = native_conflict or uncertain_boundary or bool(native and owner_run and native != owner_run)
            group = native if session.get("run_step_requires_native_id") else native or owner_run
            human_owner = owner if owner_run == group else None
            possible = {key for key in (native, owner_run) if key is not None}
            # A conflict recorded by L1 can hide the other edge. With no run
            # evidence or no bounded set of alternatives, any local run may own it.
            open_scope = (native_conflict or uncertain_boundary or not possible
                          or (session.get("run_step_requires_native_id") and native is None))
            explicit_candidates = step.get("candidate_native_turn_ids")
            if native_conflict and isinstance(explicit_candidates, list):
                candidates = {identifier(value) for value in explicit_candidates}
                if len(candidates) >= 2 and None not in candidates:
                    possible.update(candidates)
                    open_scope = uncertain_boundary
            origin = identifier(step.get("native_run_source_session_id"))
            foreign = origin is not None and origin != session_scope
            if foreign:
                # A sibling can independently reuse the local run and call IDs.
                group, human_owner, possible, open_scope, conflict = None, None, set(), False, False
            elif step.get("counting_only_branch") and (origin is None or native is None):
                group, human_owner = None, None
                possible = {native} if native is not None else set()
                open_scope = native is None
            call_id = identifier(step.get("call_id"))
            if call_id is None:
                # The canonical L1 counting list already owns this observed call.
                # Do not conflate calls merely because their arguments or times match.
                coverage["execution_records_without_call_id"] += 1
                key = ("canonical_record", coverage["execution_call_records"])
            elif step.get("counting_only_branch") and origin is None:
                # An unscoped branch reference cannot authenticate a same-ID local call.
                key = ("unscoped_branch", step["counting_only_branch"], call_id)
            else:
                key = ("call", origin if foreign else session_scope, call_id)
            calls[key].append(CallObservation(group, human_owner, conflict, possible, open_scope))

    for ordinal, turn in enumerate(session["turns"], 1):
        run, conflict = run_boundary(turn)
        coverage["human_inputs"] += 1
        if run is None:
            coverage["inputs_without_proven_run"] += 1
            unplaced_inputs += 1
        else:
            groups[run].append((ordinal, turn))
        observe(turn.get("steps", []), run, ordinal, conflict)
    observe(session.get("unassigned_steps", []))

    counts = defaultdict(Counter)
    uncertain_runs = set()
    for observations in calls.values():
        coverage["duplicate_execution_records"] += len(observations) - 1
        keys = {row.run for row in observations if row.run is not None}
        conflict = len(keys) > 1 or any(row.conflicting for row in observations)
        if conflict or not keys:
            for row in observations:
                uncertain_runs.update(groups if row.open_scope else row.possible_runs)
        if conflict:
            coverage["steps_with_conflicting_run_evidence"] += 1
            continue
        if not keys:
            coverage["steps_without_proven_run"] += 1
            continue
        run = keys.pop()
        if run not in groups:
            coverage["steps_without_retained_human_in_run"] += 1
            continue
        owners = {row.owner for row in observations if row.run == run and row.owner is not None}
        bucket = "individually_assigned_steps" if len(owners) == 1 else "run_only_steps"
        counts[run][bucket] += 1

    coverage["human_runs"] += len(groups)
    coverage["sessions_with_human_run_evidence"] += bool(groups)
    rows = []
    partial_runs = {identifier(value) for value in session.get("window_partial_native_runs", [])}
    dedup_partial_runs = {identifier(value) for value in session.get("dedup_partial_native_runs", [])}
    for step in session.get("window_unplaced_steps", []):
        if is_execution(step):
            native, _ = run_boundary(step)
            uncertain_runs.update(groups if native is None else (native,))
    for run, inputs in groups.items():
        assigned = counts[run]["individually_assigned_steps"]
        run_only = counts[run]["run_only_steps"]
        if run in partial_runs or run in dedup_partial_runs:
            # Overlap is charged to the window first, so every record reconciles once.
            reason = "window_partial_runs" if run in partial_runs else "dedup_partial_runs"
            coverage[reason] += 1
            coverage["inputs_in_" + reason] += len(inputs)
            coverage["steps_in_" + reason] += assigned + run_only
            continue
        observed = assigned + run_only
        if not observed:
            coverage["human_runs_without_observed_execution"] += 1
            coverage["inputs_in_runs_without_observed_execution"] += len(inputs)
        incomplete = sum(turn.get("tool_history_status") != "complete" for _, turn in inputs)
        native_statuses = {turn.get("run_tool_history_status") for _, turn in inputs}
        if native_statuses == {None}:
            history_basis = "complete_input_histories" if not incomplete else None
        else:
            history_basis = "complete_native_run" if native_statuses == {"complete"} else None
        status = "exact"
        if not history_basis or run in uncertain_runs or unplaced_inputs:
            status = "positive_lower_bound" if observed else "unknown"
        rows.append({
            "client": session["client"],
            "session_id": session["session_id"],
            "run_id": run,
            "human_inputs": len(inputs),
            "human_turns": [
                {"event_id": turn.get("event_id"), "turn_index": turn.get("turn_index", ordinal)}
                for ordinal, turn in inputs
            ],
            "inputs_without_complete_step_history": incomplete,
            "step_history_basis": history_basis,
            "step_count_status": status,
            "step_count": observed if status == "exact" else None,
            "has_unresolved_step_attribution": run in uncertain_runs,
            "session_has_unplaced_inputs": bool(unplaced_inputs),
            "individually_assigned_steps": assigned,
            "run_only_steps": run_only,
            "observed_steps": observed,
        })
    coverage["included_runs_with_partial_input_history"] += sum(
        bool(row["inputs_without_complete_step_history"]) for row in rows if row["observed_steps"])
    return rows


def _totals(rows):
    return {
        "runs": len(rows),
        "human_inputs": sum(row["human_inputs"] for row in rows),
        "observed_steps": sum(row["observed_steps"] for row in rows),
        "individually_assigned_steps": sum(row["individually_assigned_steps"] for row in rows),
        "run_only_steps": sum(row["run_only_steps"] for row in rows),
    }


def _population(rows):
    return {"runs": len(rows), "human_inputs": sum(row["human_inputs"] for row in rows)}


def _summarize(rows):
    exact = [row for row in rows if row["step_count_status"] == "exact"]
    partial = [row for row in rows if row["step_count_status"] == "positive_lower_bound"]
    unknown = [row for row in rows if row["step_count_status"] == "unknown"]
    counted = _totals(exact)
    dist = distribution([row["step_count"] for row in exact])
    return {
        **_totals(exact + partial),
        "exact": {
            **counted,
            "mean_observed_steps_per_input": ratio(counted["observed_steps"], counted["human_inputs"]),
            "median_observed_steps_per_run": dist["median"],
            "p90_observed_steps_per_run": dist["p90"],
            "max_observed_steps_per_run": dist["max"],
        },
        "confirmed_zero": _population([row for row in exact if not row["observed_steps"]]),
        "positive_lower_bound": {**_population(partial), "observed_steps": sum(row["observed_steps"] for row in partial)},
        "unknown": _population(unknown),
    }


_COVERAGE = (
    "sessions", "sessions_with_human_run_evidence", "human_inputs", "inputs_without_proven_run",
    "human_runs", "human_runs_without_observed_execution", "inputs_in_runs_without_observed_execution",
    "execution_call_records", "excluded_control_or_injected_records", "execution_records_without_call_id",
    "duplicate_execution_records", "steps_without_proven_run", "steps_with_conflicting_run_evidence",
    "steps_without_retained_human_in_run", "included_runs_with_partial_input_history",
    "window_partial_runs", "inputs_in_window_partial_runs", "steps_in_window_partial_runs",
    "dedup_partial_runs", "inputs_in_dedup_partial_runs", "steps_in_dedup_partial_runs",
)


def run_exclusion_reason(coverage):
    if not coverage["human_runs"]:
        return "已读到会话，缺少可核实的运行边界"
    if coverage["window_partial_runs"] == coverage["human_runs"]:
        return "运行跨越统计窗口，完整输入数不可判"
    if coverage["window_partial_runs"] + coverage.get("dedup_partial_runs", 0) == coverage["human_runs"]:
        return "窗口或分叉去重仅保留了运行的部分输入"
    if not coverage["execution_call_records"]:
        return "已识别真人运行，未观测到执行类调用"
    return "有真人运行和执行记录，但没有可核实且符合窗口条件的同一运行"


def run_statistics(sessions):
    """One group per client/session/native run. Counts include unsuccessful execution attempts."""
    by_client = defaultdict(list)
    coverage = defaultdict(Counter)
    for session in sessions:
        client = session["client"]
        by_client[client].extend(_session_runs(session, coverage[client]))
    rows = sorted((r for group in by_client.values() for r in group),
                  key=lambda r: (r["client"], r["session_id"], r["run_id"]))
    overall = Counter()
    for c in coverage.values():
        overall.update(c)
    return {
        "total": _summarize(rows),
        "by_client": {client: _summarize(group) for client, group in sorted(by_client.items())},
        "coverage": {
            "overall": {k: overall[k] for k in _COVERAGE},
            "by_client": {
                client: {k: c[k] for k in _COVERAGE} for client, c in sorted(coverage.items())
            },
        },
        "runs": rows,
        "method": ("按客户端和会话内可核实的原生运行分组。工具历史完整、输入和步骤归属可核对的运行进入准确分布，含零步。"
                   "准确运行的总步数除以这些运行的真人提交数，每次运行等权计算步数中位数和 P90。"
                   "证据不全但已观测执行的运行单列下限，证据不足且未观测执行的运行单列未知。"
                   "扁平合计汇总准确运行和有正数下限的运行，用于核对已观测调用。"
                   "失败的执行尝试计步，同一调用在运行内只计一次。"),
    }
