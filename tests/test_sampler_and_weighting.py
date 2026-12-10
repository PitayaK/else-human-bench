"""Tests for deterministic stratified sampling, water-flooding HT weighting, and privacy."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from semantic.sampler import (
    DEFAULT_MAX_SESSIONS,
    compute_snapshot_gap_stats,
    depth_bucket_for_session,
    is_scorable_session,
    month_bucket_for_session,
    plan_semantic_sample,
)
from semantic.scoring import aggregate_scores, render_profile_markdown
from semantic.submission import audit_submission_privacy, build_anonymous_submission


def _make_session(
    client: str,
    sid: str,
    *,
    turns: int = 4,
    month: str = "2026-06",
    metadata_only: bool = False,
    is_system_noise: bool = False,
) -> dict:
    turn_list = []
    for i in range(1, turns + 1):
        if metadata_only:
            turn_list.append(
                {
                    "event_id": f"e{i}",
                    "user_text": "",
                    "user_text_status": "metadata_only",
                    "text_observed": False,
                }
            )
        else:
            turn_list.append(
                {
                    "event_id": f"e{i}",
                    "user_text": f"Turn {i} request for {sid}",
                    "user_text_status": "observed",
                    "text_observed": True,
                }
            )
    return {
        "client": client,
        "session_id": sid,
        "started_at": f"{month}-15T10:00:00Z",
        "human_turn_count": turns,
        "turns": turn_list,
        "is_system_noise": is_system_noise,
    }


def _make_l2_l3_pair(client: str, sid: str, verdict: str) -> tuple[dict, dict]:
    l2 = {
        "session_key": [client, sid],
        "total_turns": 2,
        "episodes": [
            {
                "ep_uid": f"{client}:{sid}:1",
                "u_start": 1,
                "u_end": 2,
                "stage": "S2",
                "evidence_status": "scorable",
                "events": [{"event_type": "framing_request", "turn_indices": [1], "target": "t"}],
            }
        ],
    }
    l3 = {
        "session_key": [client, sid],
        "source_blind_spots": [],
        "episodes": [
            {
                "ep_uid": f"{client}:{sid}:1",
                "stage": "S2",
                "evidence_status": "scorable",
                "checks": [
                    {
                        "check_id": "D1-C1",
                        "event_type": "framing_request",
                        "target": "t",
                        "verdict": verdict,
                        "actor_attribution": "human_authored",
                        "evidence_turns": [1],
                        "reason": "test",
                    }
                ],
                "not_triggered": [],
                "excluded_model_only": [],
            }
        ],
    }
    return l2, l3


class TestSamplerAndWeighting(unittest.TestCase):
    def test_default_cap_is_100_and_small_user_runs_full(self) -> None:
        self.assertEqual(DEFAULT_MAX_SESSIONS, 100)
        sessions = [_make_session("codex", f"s{i:03d}", turns=(i % 25) + 1) for i in range(80)]
        plan = plan_semantic_sample(sessions)
        self.assertEqual(len(plan.selected_sessions), len(sessions))
        self.assertEqual(plan.metadata["policy"], "full_scorable")
        self.assertNotIn("estimated_ci95_pp", plan.metadata)
        self.assertFalse(plan.metadata["weighted"])

    def test_noise_and_metadata_only_excluded_while_gap_stats_preserved(self) -> None:
        sessions = []
        for i in range(10):
            sessions.append(_make_session("codex", f"ok{i}", turns=3))
        for i in range(10):
            sessions.append(_make_session("gemini_desktop", f"gap{i}", turns=3, metadata_only=True))
        sessions.append(_make_session("codex", "noise1", turns=2, is_system_noise=True))

        plan = plan_semantic_sample(sessions, max_sessions=200)
        self.assertEqual(len(plan.selected_sessions), 10)
        self.assertEqual(plan.metadata["excluded_non_scorable_sessions"]["metadata_only"], 10)
        self.assertEqual(plan.metadata["excluded_non_scorable_sessions"]["system_noise"], 1)
        # True non-noise gap ratio must be 0.50 (30 gap turns / 60 non-noise turns), never hidden!
        self.assertAlmostEqual(plan.metadata["full_snapshot_gap_stats"]["gap_ratio"], 0.5, places=3)

    def test_gap_threshold_uses_exact_ratio(self):
        observed = {"user_text": "x"}
        missing = {"user_text_status": "metadata_only"}
        stats = compute_snapshot_gap_stats([{"turns": [observed] * 7002 + [missing] * 3001}])
        self.assertGreater(stats["gap_ratio"], 0.30)
        self.assertEqual(stats["gap_ratio"], 3001 / 10003)

    def test_month_and_depth_stratification_proportional_and_deterministic(self) -> None:
        sessions = []
        clients = ["codex", "claude_code", "claude_chat"]
        months = ["2026-03", "2026-06", "2026-09", "2026-11"]
        depths = [1, 4, 12, 28]
        for c in clients:
            idx = 0  # Native session IDs can repeat across clients.
            for m in months:
                for d in depths:
                    for _ in range(10):  # 3 * 4 * 4 * 10 = 480 scorable sessions
                        sessions.append(_make_session(c, f"s{idx:04d}", turns=d, month=m))
                        idx += 1

        plan_a = plan_semantic_sample(sessions)
        plan_b = plan_semantic_sample(list(reversed(sessions)))

        self.assertEqual(len(plan_a.selected_sessions), 100)
        self.assertEqual(plan_a.metadata["policy"], "stratified_sessions")
        self.assertEqual(plan_a.metadata["stratification"], ["month", "depth_bucket"])
        self.assertTrue(plan_a.metadata["weighted"])
        self.assertEqual(plan_a.selected_sessions, plan_b.selected_sessions)
        self.assertEqual(plan_a.session_weights, plan_b.session_weights)

        strata = {tuple(row["cell"]): row for row in plan_a.metadata["strata"]}
        depth_buckets = ("1-2", "3-6", "7-20", "21+")
        self.assertEqual(set(strata), {(month, depth) for month in months for depth in depth_buckets})
        for (month, depth), row in strata.items():
            selected = [s for s in plan_a.selected_sessions
                        if month_bucket_for_session(s) == month and depth_bucket_for_session(s) == depth]
            self.assertEqual(row["population"], 30)  # All three clients share this stratum.
            self.assertIn(len(selected), (6, 7))
            self.assertEqual(row["selected"], len(selected))
            self.assertEqual(row["probability"], len(selected) / 30)
            for s in selected:
                self.assertEqual(plan_a.session_weights[f"{s['client']}:{s['session_id']}"], 30 / len(selected))

        # Adding 30 new sessions in a new month should preserve high overlap of earlier selected sessions.
        sessions_next = sessions + [_make_session("codex", f"new{i:03d}", turns=12, month="2026-12") for i in range(30)]
        plan_next = plan_semantic_sample(sessions_next)
        self.assertGreaterEqual(len(plan_a.session_weights.keys() & plan_next.session_weights.keys()), 87)

        # force_full overrides cap completely.
        plan_full = plan_semantic_sample(sessions, force_full=True)
        self.assertEqual(len(plan_full.selected_sessions), len(sessions))
        self.assertEqual(plan_full.session_weights, {f"{s['client']}:{s['session_id']}": 1.0 for s in sessions})
        self.assertEqual(plan_full.metadata["policy"], "full_scorable")

    def test_water_flooding_protection_triggers_ht_weights_and_unbiased_scoring(self) -> None:
        # 85% shallow 1-turn sessions (850) + 15% deep 15-turn sessions (150) = 1,000 sessions.
        # Under proportional two stages, deep would get only 30 (< 40 floor), so flood guard boosts deep to 40
        # and assigns exact Horvitz-Thompson weights so the weighted check mean equals exact population mean!
        sessions = []
        for i in range(850):
            sessions.append(_make_session("claude_chat", f"sh{i:04d}", turns=1, month="2026-08"))
        for i in range(150):
            sessions.append(_make_session("codex", f"dp{i:04d}", turns=15, month="2026-08"))

        plan = plan_semantic_sample(sessions, max_sessions=200)
        self.assertTrue(plan.metadata["water_flooding_protection_applied"])
        self.assertTrue(plan.metadata["weighted"])
        self.assertEqual(plan.metadata["policy"], "stratified_sessions")

        n_deep = sum(1 for s in plan.selected_sessions if depth_bucket_for_session(s) in ("7-20", "21+"))
        n_shallow = len(plan.selected_sessions) - n_deep
        self.assertEqual(n_deep, 40)
        self.assertEqual(n_shallow, 160)

        # Suppose every shallow session scores BASIC (0.5) and every deep session scores STRONG (1.0).
        # True population D1-C1 mean = 0.85 * 0.5 + 0.15 * 1.0 = 0.575 (57.50%).
        # Unweighted over-sampled mean would be biased high: 0.80 * 0.5 + 0.20 * 1.0 = 0.600 (60.00%).
        # HT-weighted score MUST recover 57.50% EXACTLY!
        l2_list, l3_list = [], []
        for s in plan.selected_sessions:
            v = "STRONG" if s["client"] == "codex" else "BASIC"
            l2, l3 = _make_l2_l3_pair(s["client"], s["session_id"], v)
            l2_list.append(l2)
            l3_list.append(l3)

        rep = aggregate_scores(
            l2_list,
            l3_list,
            session_weights=plan.session_weights,
            sampling_meta=plan.metadata,
        )
        self.assertAlmostEqual(rep["checks"]["D1-C1"]["score_pct"], 57.5, places=2)
        self.assertTrue(rep["composite"].get("horvitz_thompson_weighted"))
        # Observed integer counts remain exact real counts (never inflated by weights).
        self.assertEqual(rep["checks"]["D1-C1"]["strong"], 40)
        self.assertEqual(rep["checks"]["D1-C1"]["basic"], 160)
        self.assertEqual(rep["checks"]["D1-C1"]["n"], 200)

        # Markdown rendering includes sampling note cleanly.
        md = render_profile_markdown(rep)
        self.assertNotIn("95% 抽样误差", md)
        self.assertEqual(rep["composite"]["graduation_status"], "provisional_partial_coverage")
        self.assertEqual(rep["composite"]["final_score_pct"], 11.5)

        # Anonymous submission includes privacy-safe sampling metadata with 0 violations!
        sub = build_anonymous_submission(rep, l2_list, l3_list)
        self.assertEqual(audit_submission_privacy(sub), [])
        smp_out = sub["capability_profile"]["coverage"]["sampling"]
        self.assertEqual(smp_out["policy"], "stratified_sessions")
        self.assertEqual(smp_out["total_scorable_sessions"], 1000)
        self.assertEqual(smp_out["sampled_sessions"], 200)
        self.assertTrue(smp_out["weighted"])


if __name__ == "__main__":
    unittest.main()
