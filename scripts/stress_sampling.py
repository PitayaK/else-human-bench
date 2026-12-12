#!/usr/bin/env python3
"""Exercise the production sampler and scoring on fixed, fictional numeric populations.

No snapshot, model, or guest data. These counterexamples test assumptions about
sampling variance and coverage. They do not estimate user or model performance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from statistics import mean, median
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantic.context_builder import SessionView
from semantic.l3_judge import decision_point_id
from semantic.sampler import DEFAULT_MAX_DECISIONS, DEFAULT_MAX_SESSIONS, plan_decision_sample, plan_semantic_sample
from semantic.schemas import DIMENSIONS, EVENT_TO_CHECKS
from semantic.scoring import aggregate_scores

# One synthetic unit per event, including paired questions at a common cutoff.
# Each row describes a sampling unit, not a transcript for a segmenter to label.
EVENTS = (
    "framing_request", "cross_session_handoff", "constrained_change",
    "unverified_claim_or_tradeoff", "external_fault_report", "agent_drift_or_stall",
    "delivery_or_release_gate", "revision_feedback", "decision_fork", "method_reuse_opportunity",
)
LEVELS = ("FAIL", "BASIC", "BASIC", "STRONG")


def population(scenario):
    rng = random.Random(20261212)
    sessions, pairs, votes = [], {}, {}
    for i in range(480):
        view = SessionView("fiction", str(i), [])
        sessions.append({"client": view.client, "session_id": view.session_id,
                         "started_at": f"2026-{i // 40 + 1:02d}-01", "turns": [{"user_text": "x"}] * 10})
        arcs = []
        for turn, event in enumerate(EVENTS, 1):
            if scenario == "sparse" and event in ("cross_session_handoff", "method_reuse_opportunity") and i % 40:
                continue
            uid = f"{view.target_key}:{turn}"
            arcs.append({"ep_uid": uid, "stage": "S1", "evidence_status": "scorable",
                         "u_start": turn, "u_end": turn,
                         "events": [{"event_type": event, "target": uid, "turn_indices": [turn]}]})
            key = decision_point_id(uid, turn)
            checks = []
            for cid in EVENT_TO_CHECKS[event]:
                verdict = {"independent": rng.choice(LEVELS), "clustered": LEVELS[i % 4],
                           "sparse": "BASIC"}[scenario]
                checks.append({"check_id": cid, "verdict": verdict, "target": uid})
            votes[key] = {"ep_uid": key, "checks": checks}
        pairs[view.session_id] = (view, {"session_key": view.session_key, "episodes": arcs})
    return sessions, pairs, votes


def replay(frame, salt, sessions, decisions):
    rows, pairs, votes = frame
    first = plan_semantic_sample(rows, max_sessions=sessions, salt=salt)
    selected = [pairs[s["session_id"]] for s in first.selected_sessions]
    second = plan_decision_sample(selected, max_decisions=decisions, salt=salt,
                                  session_weights=first.session_weights)
    scored = [{"session_key": view.session_key, "episodes": [
        votes[decision_point_id(ep["ep_uid"], cutoff)] for ep in record["episodes"]
        for cutoff in sorted(second.selected_points.get(ep["ep_uid"], ()))
    ]} for view, record in selected]
    report = aggregate_scores([r for _, r in selected], scored, episode_weights=second.episode_weights)
    return (report["composite"]["final_score_pct"],
            [report["dimensions"][d]["raw_score_pct"] for d in DIMENSIONS])


def summarize(scenario, runs, sessions, decisions):
    frame = population(scenario)
    reference, dims = replay(frame, "census", None, None)
    samples = [replay(frame, f"stress-{i}", sessions, decisions) for i in range(runs)]
    within = [abs(s - reference) <= 3 for s, _ in samples]
    complete = [None not in d for _, d in samples]
    joint = [ok and full and all(abs(x-y) <= 7 for x, y in zip(d, dims))
             for ok, full, (_, d) in zip(within, complete, samples)]
    return {"scenario": scenario, "repeats": runs, "l2": sessions, "l3": decisions,
            "full_score": reference, "median_score": median(s for s, _ in samples),
            "mean_difference_pp": round(mean(s - reference for s, _ in samples), 3),
            "composite_within_3": mean(within), "all_dimensions_reportable": mean(complete),
            "joint_within_3_and_7": mean(joint)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--sessions", type=int, default=DEFAULT_MAX_SESSIONS)
    parser.add_argument("--decisions", type=int, default=DEFAULT_MAX_DECISIONS)
    args = parser.parse_args()
    if min(args.repeats, args.sessions, args.decisions) < 1:
        parser.error("All arguments must be positive")
    for name in ("independent", "clustered", "sparse"):
        print(json.dumps(summarize(name, args.repeats, args.sessions, args.decisions)), flush=True)
