#!/usr/bin/env python3
"""Automated validation harness for Phase 2:
1. `calibrate`: run real LLM L2 + L3 across all calibration sample groups
   in `docs/CALIBRATION_SAMPLES.json`, checking stage accuracy, event recall, verdict
   agreement, and all 4 zero-regression guards.
2. `dual-holdout`: run two independent real LLM annotators blindly on a stratified
   cross-user, cross-client, cross-domain real holdout sample and compute all 4
   agreement & drift gates from `docs/L2_SEGMENTER_SPEC.md` §7.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.cli_diagnostics import RedactingArgumentParser, run_cli
from pipeline.redaction import redact_data, redact_text
from semantic.cache import SemanticCache
from semantic.context_builder import SnapshotEvidence, SessionView, build_calibration_view, build_session_view, index_session_turns, load_snapshot_sessions
from semantic.l2_segmenter import segment_session
from semantic.l3_judge import judge_session
from semantic.llm_client import LLMBackend, create_backend
from semantic.pipeline import _extract_d5_session_context, evaluate_session_views
from semantic.repeated_inputs import index_repeated_inputs
from semantic.schemas import CHECKS, VERDICT_POINTS, normalize_target


def _iter_calibration_cases(cal_path: Path) -> list[tuple[dict, dict | None, str]]:
    data = redact_data(json.loads(cal_path.read_text(encoding="utf-8")))
    out = []
    for sample in data["samples"]:
        if "paired_cases" in sample:
            for case in sample["paired_cases"]:
                out.append((sample, case, case["case_id"]))
        else:
            out.append((sample, None, sample["sample_id"]))
    return out


def _evaluate_calibration_case(
    sample: dict,
    case: dict | None,
    backend: LLMBackend,
    cache: SemanticCache,
    manifest_sha: str,
) -> dict:
    view, main_seq, expected = build_calibration_view(sample, case)
    exp_l2 = expected["expected_l2"]
    exp_l3 = expected["expected_l3"] or []

    l2 = segment_session(view, backend, manifest_sha256=manifest_sha, cache=cache)
    l3 = judge_session(view, l2, backend, manifest_sha256=manifest_sha, cache=cache)

    # Find predicted episode(s) overlapping the target `main_seq` turns.
    overlapping = [ep for ep in l2["episodes"] if any(ep["u_start"] <= t <= ep["u_end"] for t in main_seq)]
    pred_stages = [ep["stage"] for ep in overlapping]
    pred_statuses = [ep["evidence_status"] for ep in overlapping]

    exp_stage = exp_l2.get("stage")
    if exp_stage == "MERGE_INTO_PREV_S2":
        prev_seq = view.calibration_meta["prev_seq_indices"]
        # Merged into preceding S2 means a single S2 episode covers both prev and main turns.
        merged_s2 = any(
            ep["stage"] == "S2"
            and all(ep["u_start"] <= t <= ep["u_end"] for t in main_seq)
            and (not prev_seq or ep["u_start"] <= prev_seq[-1])
            for ep in l2["episodes"]
        )
        stage_ok = merged_s2
        pred_stage_label = "MERGED_S2" if merged_s2 else "+".join(str(s) for s in pred_stages)
    elif exp_stage is None:
        stage_ok = all(ep["stage"] is None and ep["evidence_status"] == "unscorable_evidence_gap" for ep in overlapping)
        pred_stage_label = f"None({','.join(pred_statuses)})"
    else:
        stage_ok = len(overlapping) == 1 and overlapping[0]["stage"] == exp_stage
        if exp_l2.get("is_sim"):
            stage_ok = stage_ok and bool(overlapping[0].get("is_sim"))
        pred_stage_label = "+".join(
            f"{ep['stage']}{'(sim)' if ep.get('is_sim') else ''}" for ep in overlapping
        )

    # Compare opportunities in the annotated target scope. Gold evidence uses the
    # original transcript turn numbers, model output uses the local view's indices.
    orig_to_seq = view.calibration_meta["orig_to_seq"]
    expected_events = [
        {**ev, "turn_indices": [orig_to_seq[t] for t in ev["turn_indices"] if t in orig_to_seq]}
        for ev in (exp_l2.get("events") or [])
    ]
    target_turns = set(main_seq)
    for event in expected_events:
        target_turns.update(event["turn_indices"])
    predicted_events = [ev for ep in l2["episodes"] for ev in (ep.get("events") or [])
                        if target_turns.intersection(ev["turn_indices"])]
    event_counts = _match_events(expected_events, predicted_events)
    exp_events = [ev["event_type"] for ev in expected_events]
    pred_events = [ev["event_type"] for ev in predicted_events]
    exp_event_hits = event_counts["matched"]

    # Also check excluded negative cases (e.g., CAL-07B, CAL-11C, CAL-08, CAL-13) emit zero unwanted events.
    unwanted_events = list(pred_events) if not exp_events else []

    # L3 verdict agreement across overlapping episodes (supports v2.1 STRONG/BASIC/FAIL/EXCLUDED_MODEL_ONLY).
    overlap_uids = {ep["ep_uid"] for ep in overlapping}
    pred_checks: dict[str, list[dict]] = {}
    for ep_j in l3["episodes"]:
        if ep_j["ep_uid"] in overlap_uids:
            for chk in [*(ep_j.get("checks") or []), *(ep_j.get("excluded_model_only") or []), *(ep_j.get("not_triggered") or [])]:
                pred_checks.setdefault(chk["check_id"], []).append(chk)

    def _verdict_matches(expected_v: str, actual_v: str) -> bool:
        if expected_v == "PASS":
            return actual_v in {"STRONG", "BASIC"}
        return actual_v == expected_v

    check_results = []
    for exp_c in exp_l3:
        cid = exp_c["check_id"]
        exp_v = exp_c["verdict"]
        found = pred_checks.get(cid) or []
        matched = any(
            _verdict_matches(exp_v, c["verdict"])
            and (not exp_c.get("target") or normalize_target(exp_c["target"]) == normalize_target(c.get("target", "")))
            for c in found
        )
        check_results.append(
            {
                "check_id": cid,
                "expected": exp_v,
                "predicted": [c["verdict"] for c in found] or ["MISSING"],
                "matched": matched,
                "actor_attributions": [c["actor_attribution"] for c in found],
            }
        )

    # Zero-regression guard checks.
    guard_failures: list[str] = []
    sid = view.calibration_meta["sample_id"]
    if sid == "CAL-03":
        if "D1-C1" in pred_checks or "D1-C2" in pred_checks:
            guard_failures.append("Guard1 FAIL: credited upstream possible_text_sources turn as D1-C1/C2")
    if sid in ("CAL-05B-FAIL", "CAL-06"):
        if "delivery_or_release_gate" not in pred_events:
            guard_failures.append(f"Guard2 FAIL: merged signoff {sid} missed delivery_or_release_gate")
        if sid == "CAL-05B-FAIL" and "decision_fork" not in pred_events:
            guard_failures.append("Guard2 FAIL: merged signoff CAL-05B-FAIL missed decision_fork")
    if sid == "CAL-13":
        if not stage_ok or pred_checks:
            guard_failures.append("Guard3 FAIL: metadata_only turn was misclassified or scored")
    if sid == "CAL-11C-AUTO-INJECT-EXCLUDED":
        if "method_reuse_opportunity" in pred_events or "D5-C1" in pred_checks:
            guard_failures.append("Guard4 FAIL: auto-loaded CLAUDE.md credited as D5-C1")

    return {
        "sample_id": sid,
        "domain": view.calibration_meta["domain"],
        "expected_stage": f"{exp_stage}{'(sim)' if exp_l2.get('is_sim') else ''}",
        "predicted_stage": pred_stage_label,
        "stage_ok": stage_ok,
        "expected_events": exp_events,
        "predicted_events": pred_events,
        "event_matches": event_counts,
        "event_hits": exp_event_hits,
        "event_total": len(exp_events),
        "unwanted_events": unwanted_events,
        "check_results": check_results,
        "all_pred_checks": {cid: [c["verdict"] for c in lst] for cid, lst in pred_checks.items()},
        "guard_failures": guard_failures,
        "l2": l2,
        "l3": l3,
    }


def run_calibrate(
    cal_path: Path,
    output_dir: Path,
    backend: LLMBackend,
    *,
    workers: int = 4,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    cal_sha = hashlib.sha256(cal_path.read_bytes()).hexdigest()
    cases = _iter_calibration_cases(cal_path)
    ordered: list[dict | None] = [None] * len(cases)
    with SemanticCache(output_dir / "calibration_cache.sqlite") as cache:
        if workers <= 1:
            for idx, (sample, case, cid) in enumerate(cases, 1):
                print(f"[calibrate {idx}/{len(cases)}] {cid} ...", flush=True)
                res = _evaluate_calibration_case(sample, case, backend, cache, cal_sha)
                ordered[idx - 1] = res
                print(
                    f"  stage={'OK' if res['stage_ok'] else 'DIFF'} ({res['predicted_stage']} vs {res['expected_stage']}), "
                    f"events={res['event_hits']}/{res['event_total']}, "
                    f"checks={sum(c['matched'] for c in res['check_results'])}/{len(res['check_results'])}, "
                    f"guards={'OK' if not res['guard_failures'] else res['guard_failures']}",
                    flush=True,
                )
        else:
            done = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {
                    pool.submit(_evaluate_calibration_case, sample, case, backend, cache, cal_sha): (idx, cid)
                    for idx, (sample, case, cid) in enumerate(cases)
                }
                for fut in as_completed(fut_map):
                    idx, cid = fut_map[fut]
                    res = fut.result()
                    ordered[idx] = res
                    done += 1
                    print(
                        f"[calibrate {done}/{len(cases)}] {cid}: "
                        f"stage={'OK' if res['stage_ok'] else 'DIFF'} ({res['predicted_stage']} vs {res['expected_stage']}), "
                        f"events={res['event_hits']}/{res['event_total']}, "
                        f"checks={sum(c['matched'] for c in res['check_results'])}/{len(res['check_results'])}, "
                        f"guards={'OK' if not res['guard_failures'] else res['guard_failures']}",
                        flush=True,
                    )
    results = [r for r in ordered if r is not None]

    stage_acc = sum(1 for r in results if r["stage_ok"]) / len(results)
    ev_hits = sum(r["event_hits"] for r in results)
    ev_tot = sum(r["event_total"] for r in results)
    ev_recall = (ev_hits / ev_tot) if ev_tot else 1.0
    event_counts = Counter()
    for row in results:
        event_counts.update(row["event_matches"])
    chk_hits = sum(c["matched"] for r in results for c in r["check_results"])
    chk_tot = sum(len(r["check_results"]) for r in results)
    chk_acc = (chk_hits / chk_tot) if chk_tot else 1.0
    all_guards = [g for r in results for g in r["guard_failures"]]

    summary = {
        "judge_model": backend.model_id,
        "cases_total": len(results),
        "stage_accuracy": round(stage_acc, 4),
        "event_recall": round(ev_recall, 4),
        "event_matches": dict(event_counts),
        "event_hits": ev_hits,
        "event_total": ev_tot,
        "check_agreement": round(chk_acc, 4),
        "check_hits": chk_hits,
        "check_total": chk_tot,
        "zero_regression_guards_passed": len(all_guards) == 0,
        "guard_failures": all_guards,
        "passed_all_gates": (stage_acc >= 0.90 and ev_recall >= 0.90 and chk_acc >= 0.90 and not all_guards),
        "cases": results,
    }
    (output_dir / "calibration_report.json").write_text(
        json.dumps(redact_data(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_lines = [
        f"# Phase 2 校准集验收报告（{len(results)} 用例）",
        "",
        "旧样卷的 PASS 同时接受 BASIC 和 STRONG。此项只检验旧标尺，无法验证三档之间的区分。",
        "",
        f"- **评判模型**：`{summary['judge_model']}`",
        f"- **L2 阶段准确率**：`{stage_acc*100:.1f}%`（目标 `>= 90%`）",
        f"- **L2 事件召回率**：`{ev_recall*100:.1f}%`（{ev_hits}/{ev_tot}，目标 `>= 90%`）",
        f"- **L3 判定一致率**：`{chk_acc*100:.1f}%`（{chk_hits}/{chk_tot}，目标 `>= 90%`）",
        f"- **4 条零回归护栏**：{'全部通过 ✅' if not all_guards else '失败 ❌: ' + '; '.join(all_guards)}",
        f"- **综合结论**：{'**PASS ✅**' if summary['passed_all_gates'] else '**NEEDS_TUNING ⚠️**'}",
        "",
        "| 用例 | 阶段(预期 → 实测) | 事件召回 | 考题命中 | 护栏 |",
        "|---|---|---:|---:|---|",
    ]
    for r in results:
        c_hit = sum(c["matched"] for c in r["check_results"])
        c_tot = len(r["check_results"])
        md_lines.append(
            f"| `{r['sample_id']}` | {r['expected_stage']} → {r['predicted_stage']} {'✅' if r['stage_ok'] else '❌'} | "
            f"{r['event_hits']}/{r['event_total']} | {c_hit}/{c_tot} | "
            f"{'✅' if not r['guard_failures'] else '❌'} |"
        )
    (output_dir / "calibration_report.md").write_text(redact_text("\n".join(md_lines) + "\n"), encoding="utf-8")
    return summary


def _match_events(reference: list[dict], prediction: list[dict], *, tolerance: int = 1) -> dict[str, int]:
    """Maximum one-to-one matches by type, normalized object and an overlapping decision turn ± tolerance."""
    def group(events):
        groups = defaultdict(list)
        for event in events:
            key = (event["event_type"], normalize_target(event["target"]))
            groups[key].append(set(event["turn_indices"]))
        return groups

    expected_groups = group(reference)
    matched = duplicates = 0
    for key, predicted_turns in group(prediction).items():
        expected_turns = expected_groups[key]
        edges = []
        for turns in predicted_turns:
            nearby = {t + offset for t in turns for offset in range(-tolerance, tolerance + 1)}
            edges.append([r for r, other in enumerate(expected_turns) if nearby & other])

        # Augment the assignment rather than greedily consuming a reference that another event needs.
        ref_owner = {}
        for start in range(len(edges)):
            queue = deque([start])
            parent = {start: None}
            while queue:
                pred = queue.popleft()
                for ref in edges[pred]:
                    owner = ref_owner.get(ref)
                    if owner is None:
                        while True:
                            ref_owner[ref] = pred
                            if parent[pred] is None:
                                break
                            pred, ref = parent[pred]
                        queue.clear()
                        break
                    if owner not in parent:
                        parent[owner] = (pred, ref)
                        queue.append(owner)
        matched += len(ref_owner)
        owners = set(ref_owner.values())
        unsupported_signatures = set()
        for idx, options in enumerate(edges):
            if idx in owners:
                continue
            signature = frozenset(predicted_turns[idx])
            if options or signature in unsupported_signatures:
                duplicates += 1
            elif not options:
                unsupported_signatures.add(signature)
    return {"matched": matched, "missed": len(reference) - matched,
            "false_positive": len(prediction) - matched, "duplicate_predictions": duplicates}


def _boundary_hits(a: list[int], b: list[int], tolerance: int) -> int:
    """Maximum number of ordered one-to-one boundary pairs within tolerance."""
    i = j = hits = 0
    while i < len(a) and j < len(b):
        if a[i] < b[j] - tolerance:
            i += 1
        elif b[j] < a[i] - tolerance:
            j += 1
        else:
            hits += 1
            i += 1
            j += 1
    return hits


def _paired_checks(run_a: dict, run_b: dict) -> dict:
    """Compare only unambiguous same-session, same-object and same-cutoff opportunities."""
    def index(run):
        cutoffs = {(tuple(s["session_key"]), c["candidate_id"]): max(c["event_turn_indices"])
                   for s in run["l2_sessions"] for ep in s["episodes"] for c in ep.get("candidate_checks", [])}
        found = {cid: defaultdict(list) for cid in CHECKS}
        for session in run.get("l3_sessions", []):
            skey = tuple(session["session_key"])
            for ep in session["episodes"]:
                for bucket in ("checks", "excluded_model_only", "not_triggered"):
                    for c in ep.get(bucket, []):
                        cutoff = ep.get("decision_cutoff") or cutoffs.get((skey, c.get("candidate_id")))
                        identity = (skey, normalize_target(c["target"]), cutoff)
                        found[c["check_id"]][identity].append(c)
        return found

    left, right = index(run_a), index(run_b)
    result = {}
    for cid, a in left.items():
        b = right[cid]
        matches = [(a[key][0], b[key][0]) for key in a.keys() & b.keys()
                   if key[-1] is not None and len(a[key]) == len(b[key]) == 1]
        transitions = Counter((x["verdict"], y["verdict"]) for x, y in matches)
        deltas = [VERDICT_POINTS[y["verdict"]] - VERDICT_POINTS[x["verdict"]] for x, y in matches
                  if x["verdict"] in VERDICT_POINTS and y["verdict"] in VERDICT_POINTS]
        result[cid] = {
            "paired": len(matches), "unpaired_a": sum(map(len, a.values())) - len(matches),
            "unpaired_b": sum(map(len, b.values())) - len(matches),
            "same_verdict": sum(n for (v, w), n in transitions.items() if v == w),
            "same_attribution": sum(x["actor_attribution"] == y["actor_attribution"] for x, y in matches),
            "both_scored": len(deltas), "same_tier": deltas.count(0),
            "mean_b_minus_a_pp": round(100 * sum(deltas) / len(deltas), 2) if deltas else None,
            "transitions": {f"{v}->{w}": n for (v, w), n in sorted(transitions.items())},
        }
    return result


def _compare_dual_runs(run_a: dict, run_b: dict) -> dict:
    """Compute the 4 hard dual-annotator metrics from `docs/L2_SEGMENTER_SPEC.md` §7."""
    l2_a = {tuple(s["session_key"]): s for s in run_a["l2_sessions"]}
    l2_b = {tuple(s["session_key"]): s for s in run_b["l2_sessions"]}

    boundary_exact_hits = 0
    boundary_tol1_hits = 0
    boundary_total = 0

    turn_total = 0
    turn_stage_match = 0
    s3_s4_turns = 0
    s3_s4_confusions = 0

    event_counts = Counter(dict.fromkeys(("matched", "missed", "false_positive", "duplicate_predictions"), 0))
    exact_cutoffs = 0
    for key in sorted(l2_a.keys() | l2_b.keys()):
        def events(records):
            return [event for ep in records.get(key, {}).get("episodes", []) for event in ep.get("events", [])]
        left, right = events(l2_a), events(l2_b)
        event_counts.update(_match_events(left, right))

        def decision_counts(rows):
            return Counter((ev["event_type"], normalize_target(ev["target"]), max(ev["turn_indices"]))
                           for ev in rows)

        exact_cutoffs += sum((decision_counts(left) & decision_counts(right)).values())
    hits, missed, false_positives = (event_counts[k] for k in ("matched", "missed", "false_positive"))

    for skey in sorted(l2_a.keys() | l2_b.keys()):
        eps_a = l2_a.get(skey, {}).get("episodes", [])
        eps_b = l2_b.get(skey, {}).get("episodes", [])

        # Gap transitions are fixed by the evidence projection, not a judge decision.
        def boundaries(episodes):
            return [curr["u_start"] for prev, curr in zip(episodes, episodes[1:])
                    if prev["stage"] is not None and curr["stage"] is not None]

        bounds_a, bounds_b = boundaries(eps_a), boundaries(eps_b)
        boundary_total += len(bounds_a) + len(bounds_b)
        boundary_exact_hits += 2 * _boundary_hits(bounds_a, bounds_b, 0)
        boundary_tol1_hits += 2 * _boundary_hits(bounds_a, bounds_b, 1)

        # Per-turn stage agreement & S3/S4 confusion rate.
        stage_a = {t: ep["stage"] for ep in eps_a for t in range(ep["u_start"], ep["u_end"] + 1)}
        stage_b = {t: ep["stage"] for ep in eps_b for t in range(ep["u_start"], ep["u_end"] + 1)}
        for t in sorted(set(stage_a) & set(stage_b)):
            sa, sb = stage_a[t], stage_b[t]
            if sa is None and sb is None:
                continue
            turn_total += 1
            if sa == sb:
                turn_stage_match += 1
            if sa in {"S3", "S4"} or sb in {"S3", "S4"}:
                s3_s4_turns += 1
                if {sa, sb} == {"S3", "S4"}:
                    s3_s4_confusions += 1

    # Dimension & composite score drift (percentage points).
    rep_a, rep_b = run_a["score_report"], run_b["score_report"]
    dim_drifts: dict[str, float | None] = {}
    for d in ("D1", "D2", "D3", "D4", "D5"):
        sa = rep_a["dimensions"][d].get("raw_score_pct")
        sb = rep_b["dimensions"][d].get("raw_score_pct")
        dim_drifts[d] = round(abs(sa - sb), 2) if (sa is not None and sb is not None) else None
    raw_a = rep_a["composite"].get("raw_score_pct")
    raw_b = rep_b["composite"].get("raw_score_pct")
    comp_drift = round(abs(raw_a - raw_b), 2) if (raw_a is not None and raw_b is not None) else None
    numeric_drifts = [v for v in dim_drifts.values() if v is not None]

    return {
        "sessions_compared": len(set(l2_a) & set(l2_b)),
        "turns_compared": turn_total,
        "boundaries_a_plus_b": boundary_total, "s3_s4_turns": s3_s4_turns,
        "paired_checks": _paired_checks(run_a, run_b),
        "boundary_exact_agreement": round(boundary_exact_hits / boundary_total, 4) if boundary_total else None,
        "boundary_tol1_agreement": round(boundary_tol1_hits / boundary_total, 4) if boundary_total else None,
        "turn_stage_agreement": round(turn_stage_match / turn_total, 4) if turn_total else None,
        "s3_s4_confusion_rate": round(s3_s4_confusions / s3_s4_turns, 4) if s3_s4_turns else None,
        "event_matches": {**dict(event_counts), "reference": "annotator_a", "turn_tolerance": 1,
                          "exact_cutoff_matches": exact_cutoffs,
                          "exact_cutoff_recall": round(exact_cutoffs / (hits + missed), 4) if hits + missed else None,
                          "exact_cutoff_precision": round(exact_cutoffs / (hits + false_positives), 4) if hits + false_positives else None,
                          "recall": round(hits / (hits + missed), 4) if hits + missed else None,
                          "precision": round(hits / (hits + false_positives), 4) if hits + false_positives else None},
        "dimension_score_drift_pp": dim_drifts,
        "max_dimension_drift_pp": max(numeric_drifts) if numeric_drifts else None,
        "dimensions_compared": len(numeric_drifts),
        "composite_raw_drift_pp": comp_drift,
    }


def select_stratified_holdout(
    local_snapshot: Path,
    friend_snapshot: Path | None,
    *,
    per_cohort_limit: int = 4,
) -> tuple[list[SessionView], list[dict]]:
    """Deterministically pick a diverse cross-user, cross-client, cross-domain holdout sample."""
    picked_views: list[SessionView] = []
    manifest_items: list[dict] = []

    def _pick_from(snap_dir: Path, cohort: str, targets: list[tuple[str, callable]]) -> None:
        all_sessions, raw_telemetry, snapshot_sha = load_snapshot_sessions(snap_dir)
        evidence = SnapshotEvidence(snap_dir)
        owners = index_session_turns(all_sessions)
        repeated_inputs = index_repeated_inputs(all_sessions)
        used = set()
        for label, pred in targets:
            for s in all_sessions:
                k = (s["client"], s["session_id"])
                if k in used:
                    continue
                if pred(s):
                    used.add(k)
                    view = build_session_view(all_sessions, s, owners_by_event=owners, evidence=evidence,
                                              repeated_inputs=repeated_inputs,
                                              d5_context=_extract_d5_session_context(raw_telemetry, *k))
                    picked_views.append(view)
                    manifest_items.append(
                        {
                            "cohort": cohort,
                            "source_snapshot_sha256": snapshot_sha,
                            "stratum": label,
                            "client": s["client"],
                            "session_id": s["session_id"],
                            "turns": len(s.get("turns") or []),
                        }
                    )
                    break

    _pick_from(
        local_snapshot,
        "user_a_local",
        [
            ("codex_medium_coding_or_iteration", lambda s: s["client"] == "codex" and 8 <= len(s["turns"]) <= 18),
            ("codex_long_40plus_windowed", lambda s: s["client"] == "codex" and 41 <= len(s["turns"]) <= 50),
            ("claude_code_project", lambda s: s["client"] == "claude_code" and 6 <= len(s["turns"]) <= 16),
            ("kimi_code_session", lambda s: s["client"] == "kimi_code" and 5 <= len(s["turns"]) <= 15),
            ("chatgpt_or_claude_web", lambda s: s["client"] in ("chatgpt", "claude_chat") and 4 <= len(s["turns"]) <= 10 and len((s["turns"][0].get("user_text") or "").strip()) >= 30),
            ("gemini_metadata_only", lambda s: s["client"] == "gemini_desktop" and 3 <= len(s["turns"]) <= 20),
        ][: per_cohort_limit + 2],
    )

    if friend_snapshot is not None:
        _pick_from(
            friend_snapshot,
            "user_b_friend",
            [
                ("friend_codex_editorial_or_layout", lambda s: s["client"] == "codex" and 5 <= len(s["turns"]) <= 12 and any(
                    k in (t.get("user_text") or "") for t in s["turns"] for k in ("公众号", "排版", "飞书", "媒体", "方案")
                )),
                ("friend_codex_skill_invocation", lambda s: s["client"] == "codex" and 1 <= len(s["turns"]) <= 12 and any(
                    "[$" in (t.get("user_text") or "") or "SKILL.md" in (t.get("user_text") or "")
                    for t in s["turns"]
                )),
                ("friend_claude_code", lambda s: s["client"] == "claude_code" and 2 <= len(s["turns"]) <= 12 and not (s["turns"][0].get("user_text") or "").startswith("/clear")),
            ][:per_cohort_limit],
        )

    return picked_views, manifest_items


def run_dual_holdout(
    local_snapshot: Path,
    friend_snapshot: Path | None,
    output_dir: Path,
    backend_a: LLMBackend,
    backend_b: LLMBackend,
    *,
    workers: int = 2,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    views, manifest_items = select_stratified_holdout(local_snapshot, friend_snapshot)
    if not views:
        raise ValueError("No holdout sessions matched the configured strata.")
    holdout_sha = hashlib.sha256(
        json.dumps(manifest_items, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    print(f"Selected {len(views)} holdout sessions ({sum(len(v.turns) for v in views)} turns):", flush=True)
    for item in manifest_items:
        print(f"  - [{item['cohort']}] {item['stratum']}: {item['client']}/{redact_text(item['session_id'])[:12]} ({item['turns']} turns)", flush=True)

    # Never share a batch, cache or score across people or between annotators.
    # Cache separation also makes A vs A a genuine test-retest experiment.
    groups = defaultdict(list)
    for view, item in zip(views, manifest_items, strict=True):
        groups[item["cohort"]].append(view)

    def pct(value):
        return "无可比样本" if value is None else f"{100 * value:.1f}%"

    bundle = {"holdout_manifest": manifest_items, "annotator_a": backend_a.model_id,
              "annotator_b": backend_b.model_id, "cohorts": {}}
    md = [
        "# 留出样本两次独立判定对照", "",
        f"- A 为 `{redact_text(backend_a.model_id)}`，B 为 `{redact_text(backend_b.model_id)}`。",
        f"- 共抽取 {len(groups)} 份来源中的 {len(views)} 场会话。按来源分别统计，未验证职业代表性。",
        "- 两次都能独立出分的维度才计算分差。缺数不能解释成一致。",
        "- 逐题只配对同一会话、同题、同一规范化对象和相同截止轮的唯一判定。未配对包含对象名差异、漏检和抽样差异。",
    ]
    for cohort, cohort_views in groups.items():
        runs = []
        for arm, backend in (("a", backend_a), ("b", backend_b)):
            prefix = f"{cohort}_{arm}"
            with SemanticCache(output_dir / f"holdout_cache_{prefix}.sqlite") as cache:
                run = evaluate_session_views(
                    cohort_views, backend, manifest_sha256=holdout_sha, cache=cache, workers=workers,
                    progress_cb=lambda d, tot, k: print(f"  [{prefix} {d}/{tot}] {k}", flush=True),
                )
            runs.append(run)
            filename = f"profile_v1_annotator_{arm}.md" if len(groups) == 1 else f"profile_v1_{prefix}.md"
            (output_dir / filename).write_text(run["profile_markdown"], encoding="utf-8")
        run_a, run_b = runs
        comp = _compare_dual_runs(run_a, run_b)
        group = {"comparison": comp, "score_report_a": run_a["score_report"], "score_report_b": run_b["score_report"]}
        bundle["cohorts"][cohort] = group
        if len(groups) == 1:
            bundle.update(group)  # Backwards-compatible, without pooling different people's scores.
        events = comp["event_matches"]
        md.extend([
            "", f"## {cohort}", "",
            f"- 对照了 {comp['sessions_compared']} 场、{comp['turns_compared']} 个可比较轮次。",
            f"- 边界精确一致率 {pct(comp['boundary_exact_agreement'])}，容差一轮 {pct(comp['boundary_tol1_agreement'])}。",
            f"- 逐轮阶段一致率 {pct(comp['turn_stage_agreement'])}，S3 与 S4 混淆率 {pct(comp['s3_s4_confusion_rate'])}。",
            f"- 以 A 为参照，事件匹配 {events['matched']} 个，漏检 {events['missed']} 个，多出 {events['false_positive']} 个，其中重复 {events['duplicate_predictions']} 个。",
            f"- 要求对象、类型和截止轮都相同时，事件匹配 {events['exact_cutoff_matches']} 个，召回率 {pct(events['exact_cutoff_recall'])}，精确率 {pct(events['exact_cutoff_precision'])}。",
            f"- 综合分差 {comp['composite_raw_drift_pp'] if comp['composite_raw_drift_pp'] is not None else '缺测'}，可比较维度 {comp['dimensions_compared']}/5。下表分差均用百分点。",
            "", "| 维度 | D1 | D2 | D3 | D4 | D5 |", "|---|---|---|---|---|---|",
            "| 绝对分差 | " + " | ".join(str(v) if v is not None else "缺测" for v in comp["dimension_score_drift_pp"].values()) + " |",
            "", "| 题目 | 已配对 | 未配对 A / B | 同归因 | 同档 / 均计分 | 均计分的平均分差 B 减 A |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for cid, row in comp["paired_checks"].items():
            gap = row["mean_b_minus_a_pp"]
            md.append(f"| {cid} | {row['paired']} | {row['unpaired_a']} / {row['unpaired_b']} | "
                      f"{row['same_attribution']} | {row['same_tier']} / {row['both_scored']} | "
                      f"{gap if gap is not None else '缺测'} |")
    (output_dir / "dual_holdout_report.json").write_text(
        json.dumps(redact_data(bundle), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "dual_holdout_report.md").write_text(redact_text("\n".join(md) + "\n"), encoding="utf-8")
    return bundle


def main(argv: list[str] | None = None) -> int:
    parser = RedactingArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_cal = sub.add_parser("calibrate", help="Run calibration verification on docs/CALIBRATION_SAMPLES.json")
    p_cal.add_argument("--calibration", type=Path, default=ROOT / "docs/CALIBRATION_SAMPLES.json")
    p_cal.add_argument("--output", type=Path, required=True)
    p_cal.add_argument("--backend", default="codex_cli")
    p_cal.add_argument("--model", default="gpt-5.6-sol")
    p_cal.add_argument("--reasoning-effort", default="low")
    p_cal.add_argument("--workers", type=int, default=4)

    p_dual = sub.add_parser("dual-holdout", help="Run blind dual-model validation on real cross-user holdout sessions")
    p_dual.add_argument("--local-snapshot", type=Path, default=ROOT / "outputs/local-v4-2026")
    p_dual.add_argument("--friend-snapshot", type=Path, default=None)
    p_dual.add_argument("--output", type=Path, required=True)
    p_dual.add_argument("--backend-a", default="codex_cli")
    p_dual.add_argument("--model-a", default="gpt-5.6-sol")
    p_dual.add_argument("--effort-a", default="low")
    p_dual.add_argument("--backend-b", default="codex_cli")
    p_dual.add_argument("--model-b", default="gpt-5.6-luna")
    p_dual.add_argument("--effort-b", default="low")
    p_dual.add_argument("--workers", type=int, default=2)

    args = parser.parse_args(argv)
    if args.mode == "calibrate":
        backend = create_backend(args.backend, model=args.model, reasoning_effort=args.reasoning_effort)
        summary = run_calibrate(args.calibration, args.output, backend, workers=args.workers)
        print(
            f"\nCALIBRATION SUMMARY: stage={summary['stage_accuracy']*100:.1f}%, "
            f"events={summary['event_recall']*100:.1f}%, checks={summary['check_agreement']*100:.1f}%, "
            f"guards_ok={summary['zero_regression_guards_passed']}, passed={summary['passed_all_gates']}"
        )
        return 0 if summary["passed_all_gates"] else 2

    backend_a = create_backend(args.backend_a, model=args.model_a, reasoning_effort=args.effort_a)
    backend_b = create_backend(args.backend_b, model=args.model_b, reasoning_effort=args.effort_b)
    bundle = run_dual_holdout(
        args.local_snapshot,
        args.friend_snapshot,
        args.output,
        backend_a,
        backend_b,
        workers=args.workers,
    )
    print("\nDUAL-HOLDOUT SUMMARY:", json.dumps({k: v["comparison"] for k, v in bundle["cohorts"].items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
