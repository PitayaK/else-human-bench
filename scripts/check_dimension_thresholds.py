#!/usr/bin/env python3
"""Offline threshold sensitivity on fictional populations. No histories or model calls.

A single production draw feeds every display/credit threshold. A separate,
uniform control arm varies only within-leaf placement of D5-C1 points.
"""
from __future__ import annotations

import argparse
import json
from math import ceil, comb, isclose, ulp
from pathlib import Path
from statistics import mean, median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.stress_sampling import LEVELS, population
from semantic.l3_judge import decision_point_id
from semantic.sampler import (
    SAMPLING_DESIGN_VERSION, DEFAULT_MAX_DECISIONS, DEFAULT_MAX_SESSIONS, _rank,
    plan_decision_sample, plan_semantic_sample,
)
from semantic.scoring import CHECK_CAP_NEFF, DIM_MIN_NEFF, DIM_FULL_CREDIT_NEFF, aggregate_scores, dimension_estimate

THRESHOLDS = (4, 5, 6, 8, 12, 16)
SCENARIOS = ("independent", "clustered", "sparse", "same_sessions", "spread48", "grouped48", "dense")
METHOD = "method_reuse_opportunity"
HANDOFF = "cross_session_handoff"


def frame_for(name):
    """Extend the original fictional work structures with paired controls."""
    if name not in SCENARIOS:
        raise ValueError("Unknown fictional work structure")
    if name in ("independent", "clustered", "sparse"):
        return population(name)
    rows, pairs, votes = population("clustered")
    for row in rows:
        i = int(row["session_id"])
        month, pos = divmod(i, 40)
        view, record = pairs[row["session_id"]]
        for ep in record["episodes"]:
            key = decision_point_id(ep["ep_uid"], ep["u_end"])
            kind = ep["events"][0]["event_type"]
            if name == "same_sessions":
                # Each of 24 sessions contributes 3 D1 and 2 D5 checks on 2 points per dimension.
                if kind in ("framing_request", "constrained_change", METHOD, HANDOFF):
                    if pos >= 2:
                        ep["events"] = []
                        del votes[key]
                    else:
                        for check in votes[key]["checks"]:
                            check["verdict"] = LEVELS[(2 * month + pos) % 4]
                continue
            # Hold D1–D4 at BASIC so only the distribution of D5 can move the score.
            if kind in (METHOD, HANDOFF):
                ep["events"] = []
                del votes[key]
            else:
                for check in votes[key]["checks"]:
                    check["verdict"] = "BASIC"
        if name == "same_sessions":
            continue
        # Every session has 14 turns regardless of where opportunities occur.
        row["turns"].extend([{"user_text": "x"}] * 4)
        if name == "dense":
            how_many, level = 4, LEVELS[pos % 4]
        elif name == "grouped48":
            how_many, level = (4 if pos == 0 else 0), LEVELS[month % 4]
        else:
            how_many, level = (1 if pos < 4 else 0), LEVELS[pos % 4]
        for turn in range(11, 15):
            uid = f"{view.target_key}:{turn}"
            events = []
            if turn < 11 + how_many:
                events.append({"event_type": METHOD, "turn_indices": [turn], "target": uid})
                key = decision_point_id(uid, turn)
                votes[key] = {"ep_uid": key, "checks": [{"check_id": "D5-C1", "verdict": level, "target": uid}]}
            record["episodes"].append({"ep_uid": uid, "u_start": turn, "u_end": turn, "stage": "S2",
                                       "evidence_status": "scorable", "events": events})
    return rows, pairs, votes


def uniform_method_points(roster, plan, first_weights, salt):
    """Uniform alternative to the production spread in the dense one-leaf control."""
    cell, = (r for r in plan.metadata["strata"] if r["cell"] == ["D5", "D5-C1"])
    points = [(session, uid) for session, events in roster.items()
              for uid, event in events.items() if event == METHOD]
    if len(points) != cell["population"]:
        raise ValueError("Control requires all method points to form one stratum")
    result = dict(plan.episode_weights)
    for _, uid in points:
        result.pop(uid, None)
    points.sort(key=lambda x: (_rank(f"episodes|{salt}", x[1]), x[1]))
    for session, uid in points[:cell["selected"]]:
        result[uid] = first_weights[session] / cell["probability"]
    if len(result) != len(plan.selected_ids):
        raise AssertionError("Decision budget changed")
    return result


def read_estimates(report):
    """Recover unrounded observation scores including those under the current threshold."""
    dims = {}
    for code, row in report["dimensions"].items():
        n, score = dimension_estimate([(c["effective_n"], c["score"]) for c in row["checks"].values() if c["n"]])
        dims[code] = (n, score, row["contributing_sessions"])
    if not isclose(credit_score(dims, DIM_FULL_CREDIT_NEFF), report["composite"]["final_score"] * 100, abs_tol=1e-9):
        raise AssertionError("Counterfactual at the production threshold must reproduce production credit")
    return dims


def draw(frame, salt, *, census=False, spread=False):
    rows, pairs, votes = frame
    first = plan_semantic_sample(rows, max_sessions=None if census else DEFAULT_MAX_SESSIONS, salt=salt)
    selected = [pairs[s["session_id"]] for s in first.selected_sessions]
    plan = plan_decision_sample(selected, max_decisions=None if census else DEFAULT_MAX_DECISIONS, salt=salt,
                                session_weights=first.session_weights)
    roster = {view.target_key: {decision_point_id(ep["ep_uid"], ep["u_end"]): ep["events"][0]["event_type"]
                               for ep in rec["episodes"] if ep["events"]} for view, rec in selected}

    def evaluate(weights):
        scored = [{"session_key": view.session_key,
                   "episodes": [votes[key] for key in roster[view.target_key] if key in weights]} for view, _ in selected]
        report = aggregate_scores([rec for _, rec in selected], scored, episode_weights=weights)
        return read_estimates(report)

    samples = {"production": evaluate(plan.episode_weights)}
    if spread:
        samples["uniform_control"] = evaluate(uniform_method_points(roster, plan, first.session_weights, salt))
    return samples


def qualifies(n, threshold):
    return n >= threshold - 8 * ulp(float(threshold))


def credit_score(dims, threshold):
    return 100 * mean((score or 0) * (1 if qualifies(n, threshold) else n / threshold)
                      for n, score, _ in dims.values())


def p90(values):
    return round(sorted(values)[ceil(0.9 * len(values)) - 1], 3) if values else None


def threshold_summary(samples, reference, threshold, *, display=None):
    display = threshold if display is None else display
    reference_total = 100 * mean(d[1] for d in reference.values())
    totals = [credit_score(s, threshold) for s in samples]
    dims = {}
    for code, (_, benchmark, _) in reference.items():
        obs = [s[code] for s in samples]
        reported = [d for d in obs if qualifies(d[0], display)]
        errors = [100 * abs(d[1] - benchmark) for d in reported]
        dims[code] = {
            "shown": len(reported), "shown_within_7": sum(e <= 7 + 1e-9 for e in errors),
            "p90_abs_error_when_shown_pp": p90(errors),
            "median_sessions_when_shown": median(d[2] for d in reported) if reported else None,
            "median_effective_n": round(median(d[0] for d in obs), 3),
        }
    return {
        "dimensions": dims,
        "mean_total_pp": round(mean(totals), 3), "bias_pp": round(mean(totals) - reference_total, 3),
        "p90_abs_total_error_pp": p90([abs(t - reference_total) for t in totals]),
        "p90_abs_retest_gap_pp": p90([abs(x - y) for x, y in zip(totals[::2], totals[1::2])]),
        "joint_within_3_and_7": sum(abs(t - reference_total) <= 3 + 1e-9 and all(
            qualifies(n, display) and abs(v - reference[k][1]) <= 0.07 + 1e-12
            for k, (n, v, _) in s.items()) for t, s in zip(totals, samples)),
    }


def scenario_summary(name, repeats):
    frame = frame_for(name)
    reference = draw(frame, "census", census=True)["production"]
    if not all(n >= max(THRESHOLDS) for n, _, _ in reference.values()):
        raise AssertionError("The full reference must not depend on the tested thresholds")
    runs = [draw(frame, f"stress-{i}", spread=name == "dense") for i in range(repeats)]
    return {"reference": reference, "arms": {
        arm: {**{str(t): threshold_summary([row[arm] for row in runs], reference, t) for t in THRESHOLDS},
              "current": threshold_summary([row[arm] for row in runs], reference, DIM_FULL_CREDIT_NEFF,
                                           display=DIM_MIN_NEFF)}
        for arm in runs[0]
    }}


def exact_same_count(n, per_session):
    """Count equal-probability draws of n checks carried in identical blocks.

    A separate thought experiment fixes the check count. Each finite population
    has 48 checks (12 FAIL, 24 BASIC, 12 STRONG) regardless of grouping.
    """
    if not (0 < n <= 48 and per_session > 0 and 12 % per_session == 0 and n % per_session == 0):
        raise ValueError("Draw size and population must fit whole blocks")
    m, k = 12 // per_session, n // per_session
    total, within, squared_error = comb(4 * m, k), 0, 0
    for lo in range(min(m, k) + 1):
        for hi in range(min(m, k - lo) + 1):
            mid = k - lo - hi
            multiplicity = comb(m, lo) * comb(m, hi) * comb(2 * m, mid)
            squared_error += multiplicity * (hi - lo) ** 2
            if abs(hi - lo) * 50 <= 7 * k:
                within += multiplicity
    return {"draws": total, "within_7": within, "fraction": within / total,
            "rmse_pp": 50 * (squared_error / total) ** 0.5 / k}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=500)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2:
        parser.error("Use an even number of draws, at least 2")
    result = {
        "repeats_per_scenario": args.repeats, "sessions": DEFAULT_MAX_SESSIONS, "decisions": DEFAULT_MAX_DECISIONS,
        "question_weight_cap": CHECK_CAP_NEFF, "sampling_design_version": SAMPLING_DESIGN_VERSION,
        "question_allocation": "equal_with_capacity", "display_threshold": DIM_MIN_NEFF,
        "full_credit_threshold": DIM_FULL_CREDIT_NEFF,
        "exact_block_comparison": {
            t: {b: exact_same_count(t, b) for b in (1, 2, 4) if t % b == 0} for t in THRESHOLDS},
        "scenarios": {},
    }
    for name in SCENARIOS:
        print(f"Fictional frame {name}", file=sys.stderr, flush=True)
        result["scenarios"][name] = scenario_summary(name, args.repeats)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
