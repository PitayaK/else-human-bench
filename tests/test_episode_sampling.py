"""Finite populations and fabricated decisions for the sampling and graduation contracts."""
from collections import Counter
from itertools import product
import json
import unittest

from scripts.build_report import render_html
from semantic.context_builder import SessionView
from semantic.sampler import (
    DEFAULT_MAX_DECISIONS, _decision_question_quotas, _systematic_indices,
    plan_decision_sample, plan_episode_sample, plan_semantic_sample,
)
from semantic.scoring import aggregate_scores, render_profile_markdown
from semantic.submission import audit_submission_privacy, build_anonymous_submission
from tests.test_sampler_and_weighting import _make_session
from semantic.schemas import CHECKS, EVENT_TO_CHECKS


def arc_population(specifications):
    pairs = []
    for i, events in enumerate(specifications):
        view = SessionView("test", str(i), [], started_at=f"2026-{1 + i % 12:02d}-01")
        episode = {"ep_uid": f"test:{i}:1", "stage": "S4", "u_start": 1, "u_end": 1,
                   "evidence_status": "scorable", "events": [
                       {"event_type": e, "target": "fixture", "turn_indices": [1]} for e in events]}
        pairs.append((view, {"session_key": view.session_key, "episodes": [episode]}))
    return pairs


def scored_rows(check_ids, verdict="STRONG"):
    checks = [{"check_id": cid, "target": str(i), "event_type": CHECKS[cid]["event_type"],
               "actor_attribution": "human_authored", "verdict": verdict, "evidence_turns": [1]}
              for i, cid in enumerate(check_ids)]
    record = {"session_key": ["test", "scoring"], "episodes": [
        {"ep_uid": "fixture", "stage": "S4", "u_start": 1, "u_end": 1, "checks": checks}]}
    return [record], [record]


class EpisodeSamplingTests(unittest.TestCase):
    def test_session_boundary_and_census(self):
        population = [_make_session("test", str(i)) for i in range(141)]
        for size, expected in [(139, 139), (140, 140), (141, 140)]:
            plan = plan_semantic_sample(population[:size])
            self.assertEqual(len(plan.selected_sessions), expected)
            self.assertNotIn("estimated_ci95_pp", plan.metadata)
            self.assertAlmostEqual(sum(plan.session_weights.values()), size)
        self.assertEqual(len(plan_semantic_sample(population, force_full=True).selected_sessions), len(population))

    def test_default_episode_census_and_explicit_cap(self):
        pairs = arc_population([["revision_feedback"]] * 501 + [[]] * 4)
        plan = plan_episode_sample(pairs)
        self.assertEqual((len(plan.selected_ids), plan.metadata["eligible_episodes"], plan.metadata["total_episodes"]),
                         (501, 501, 505))
        self.assertEqual(set(plan.episode_weights.values()), {1.0})
        capped = plan_episode_sample(pairs, max_episodes=500)
        self.assertEqual(len(capped.selected_ids), 500)
        self.assertAlmostEqual(sum(capped.episode_weights.values()), 501)
        full = plan_episode_sample(pairs, max_episodes=500, force_full=True)
        self.assertEqual(full.episode_weights, plan.episode_weights)
        self.assertEqual(capped.metadata["unit"], "work_arc")
        self.assertEqual(capped.metadata["limit"], 500)
        self.assertIsNone(full.metadata["limit"])

    def test_default_decision_cap_and_same_turn_candidates_are_atomic(self):
        pairs = arc_population([["framing_request"]] * 600)
        plan = plan_decision_sample(pairs)
        self.assertEqual(len(plan.selected_ids), 555)
        self.assertEqual(plan.metadata["limit"], DEFAULT_MAX_DECISIONS)
        self.assertEqual(plan.metadata["unit"], "decision_point")
        self.assertEqual(plan.metadata["question_coverage"]["D1-C1"], {"eligible": 600, "selected": 555})
        self.assertEqual(plan.metadata["question_coverage"]["D1-C2"], {"eligible": 600, "selected": 555})

    def test_two_cutoffs_in_one_arc_have_separate_weights_and_positive_support(self):
        pairs = arc_population([["framing_request", "revision_feedback"]])
        view, record = pairs[0]
        episode = record["episodes"][0]
        episode["u_end"] = 2
        episode["events"][1]["turn_indices"] = [2]
        all_points = plan_decision_sample(pairs, session_weights={view.target_key: 2.5})
        self.assertEqual(all_points.selected_points, {episode["ep_uid"]: {1, 2}})
        self.assertEqual(set(all_points.episode_weights.values()), {2.5})
        sampled = plan_decision_sample(pairs, max_decisions=1, session_weights={view.target_key: 2.5})
        self.assertEqual(len(sampled.selected_ids), 1)
        self.assertEqual(list(sampled.episode_weights.values()), [5.0])
        self.assertEqual(sampled.metadata["strata"][0]["probability"], 0.5)
        self.assertEqual(sampled.metadata["eligible_episodes"], 2)

    def test_decision_sampling_covers_twelve_question_leaves_within_caps(self):
        pairs = arc_population([[event] for event in EVENT_TO_CHECKS for _ in range(80)]
                               + [list(EVENT_TO_CHECKS)] * 12)
        plan = plan_decision_sample(pairs, max_decisions=300)
        repeat = plan_decision_sample(reversed(pairs), max_decisions=300)
        self.assertEqual(plan.selected_ids, repeat.selected_ids)
        self.assertEqual(plan.episode_weights, repeat.episode_weights)
        self.assertEqual(len(plan.selected_ids), 300)
        self.assertEqual({cell["cell"][1] for cell in plan.metadata["strata"]}, set(CHECKS))
        for cell in plan.metadata["strata"]:
            self.assertGreaterEqual(cell["selected"], min(cell["population"], 8))
            self.assertEqual(cell["probability"], cell["selected"] / cell["population"])
        self.assertAlmostEqual(sum(plan.episode_weights.values()), len(pairs))

    def test_question_seats_balance_available_types_and_redistribute_unused_seats(self):
        pairs = arc_population([["method_reuse_opportunity"]] * 90 + [["cross_session_handoff"]] * 10)
        for cap, counts in ((10, (5, 5)), (15, (8, 7)), (20, (10, 10)), (22, (12, 10))):
            with self.subTest(cap=cap):
                plan = plan_decision_sample(pairs, max_decisions=cap)
                self.assertEqual(plan.metadata["question_allocation"], "equal_with_capacity")
                self.assertEqual(plan.metadata["within_cell_sampling"], "systematic_session_blocks")
                self.assertEqual(tuple(row["selected"] for row in plan.metadata["strata"]), counts)
                self.assertAlmostEqual(sum(plan.episode_weights.values()), 100)
        for sizes in product(range(1, 7), repeat=3):
            for cap in range(3, sum(sizes) + 1):
                alloc = _decision_question_quotas(dict(enumerate(sizes)), cap)
                self.assertEqual(sum(alloc.values()), cap)
                for i, n in alloc.items():
                    self.assertTrue(1 <= n <= sizes[i])
                    if n < sizes[i]:
                        self.assertLessEqual(max(alloc.values()), n + 1)

    def test_systematic_draw_has_exact_equal_point_probabilities(self):
        for n in range(1, 33):
            for q in range(1, n + 1):
                counts = Counter()
                for offset in range(n):
                    indices = _systematic_indices(n, q, offset)
                    self.assertEqual(len(indices), q)
                    self.assertEqual(len(set(indices)), q)
                    counts.update(indices)
                self.assertEqual(counts, Counter(dict.fromkeys(range(n), q)))

    def test_equal_session_blocks_spread_and_keep_joint_probabilities(self):
        pairs = arc_population([["decision_fork"]] * 8)
        for view, record in pairs:
            ep, = record["episodes"]
            ep["u_end"] = 4
            ep["events"] = [{"event_type": "decision_fork", "target": f"choice-{i}",
                             "turn_indices": [i]} for i in range(1, 5)]
        weights = {view.target_key: 2 + i for i, (view, _) in enumerate(pairs)}
        rosters = set()
        for salt in ("a", "b", "c", "d"):
            plan = plan_decision_sample(pairs, max_decisions=8, salt=salt, session_weights=weights)
            rerun = plan_decision_sample(reversed(pairs), max_decisions=8, salt=salt, session_weights=weights)
            self.assertEqual(plan, rerun)
            self.assertEqual(len(plan.selected_ids), 8)
            self.assertEqual(len(plan.selected_points), 8)
            for view, record in pairs:
                ep, = record["episodes"]
                cutoff, = plan.selected_points[ep["ep_uid"]]
                uid = f"{ep['ep_uid']}/decision/{cutoff}"
                self.assertEqual(plan.episode_weights[uid], weights[view.target_key] * 4)
            rosters.add(frozenset(plan.selected_ids))
        self.assertGreater(len(rosters), 1)

    def test_tiny_decision_budget_pools_leaves_with_positive_support(self):
        pairs = arc_population([[e] for e in EVENT_TO_CHECKS for _ in range(5)])
        for cap in range(1, 12):
            plan = plan_decision_sample(pairs, max_decisions=cap)
            self.assertEqual(plan.metadata["question_allocation"], "pooled_proportional")
            self.assertEqual(len(plan.selected_ids), cap)
            self.assertAlmostEqual(sum(plan.episode_weights.values()), len(pairs))
            strata = plan.metadata["strata"]
            self.assertEqual(sum(row["population"] for row in strata), len(pairs))
            for row in strata:
                self.assertGreater(row["probability"], 0)
                self.assertEqual(row["probability"], row["selected"] / row["population"])

    def test_rare_dimensions_multidimension_and_actual_joint_weights(self):
        pairs = arc_population([["revision_feedback"]] * 600 + [["agent_drift_or_stall"]] * 8
                               + [["revision_feedback", "method_reuse_opportunity"]] * 4)
        first_weights = {v.target_key: 2.0 for v, _ in pairs}
        plan = plan_episode_sample(pairs, max_episodes=40, session_weights=first_weights)
        repeat = plan_episode_sample(reversed(pairs), max_episodes=40, session_weights=first_weights)
        self.assertEqual(plan.episode_weights, repeat.episode_weights)
        dims = plan.metadata["dimension_coverage"]
        self.assertEqual(dims["D2"], {"selected": 8, "eligible": 8})
        self.assertEqual(dims["D5"], {"selected": 4, "eligible": 4})
        self.assertEqual(dims["D3"], {"selected": 32, "eligible": 604})
        self.assertEqual(len(plan.selected_ids), 40)
        self.assertAlmostEqual(sum(plan.episode_weights.values()), 2 * len(pairs))
        for v, rec in pairs[-12:]:
            self.assertEqual(plan.episode_weights[rec["episodes"][0]["ep_uid"]], 2.0)
        for row in plan.metadata["strata"]:
            self.assertEqual(row["probability"], row["selected"] / row["population"])
            self.assertGreater(row["probability"], 0)

    def test_overlapping_rare_dimension_is_represented_without_extra_slots(self):
        specs = []
        for event in ["agent_drift_or_stall", "revision_feedback", "decision_fork"]:
            specs += [[event, "method_reuse_opportunity"]] * 2 + [[event]] * 2
        pairs = arc_population(specs + [["framing_request"]] * 20)
        for seed in ("27", "example", "repeat"):
            plan = plan_episode_sample(pairs, max_episodes=5, salt=seed)
            self.assertEqual(len(plan.selected_ids), 5)
            self.assertTrue(all(v["selected"] > 0 for v in plan.metadata["dimension_coverage"].values()))
            self.assertAlmostEqual(sum(plan.episode_weights.values()), 32)

    def test_tiny_budget_preserves_positive_support_in_every_population(self):
        pairs = arc_population([["revision_feedback"], ["method_reuse_opportunity"], ["decision_fork"]] * 11)
        plan = plan_episode_sample(pairs, max_episodes=1)
        self.assertEqual(list(plan.episode_weights.values()), [33.0])
        self.assertEqual(sum(cell["population"] for cell in plan.metadata["strata"]), 33)

    def test_small_cap_protects_rare_buckets_without_zero_probability_for_others(self):
        pairs = arc_population([["framing_request"]] * 10 + [["revision_feedback"]] * 10
                               + [["decision_fork"]] * 10 + [["agent_drift_or_stall"]] * 3
                               + [["method_reuse_opportunity"]] * 2)
        plan = plan_episode_sample(pairs, max_episodes=3)
        self.assertEqual(len(plan.selected_ids), 3)
        self.assertEqual(plan.metadata["dimension_coverage"]["D2"]["selected"], 1)
        self.assertEqual(plan.metadata["dimension_coverage"]["D5"]["selected"], 1)
        self.assertAlmostEqual(sum(plan.episode_weights.values()), len(pairs))

    def test_many_small_client_cells_share_budget_across_the_population(self):
        pairs = arc_population([["revision_feedback"]] * 1000)
        for i, (view, _) in enumerate(pairs):
            view.client = f"client-{i:04d}"
        plan = plan_episode_sample(pairs, max_episodes=20)
        self.assertEqual(len(plan.selected_ids), 20)
        # All original cells have size one; each coalesced cell has 50 units.
        self.assertEqual(set(plan.episode_weights.values()), {50})
        self.assertEqual(sum(c["population"] for c in plan.metadata["strata"]), 1000)

    def test_report_surfaces_show_coverage_instead_of_fixed_error(self):
        pairs = arc_population([["revision_feedback"]] * 24)
        design = plan_episode_sample(pairs, max_episodes=5).metadata
        l2, l3 = scored_rows(["D3-C2"] * 5)
        report = aggregate_scores(l2, l3, sampling_meta={
            "sampled_sessions": 1, "total_snapshot_sessions": 1,
            "episodes": {**design, "completed_episodes": 5},
        })
        md = render_profile_markdown(report)
        html = render_html({"report": report, "card": {}, "clients": [], "months": [],
                            "cond_deleg": {}, "ai_select": {}})
        sub = build_anonymous_submission(report, l2, l3)
        for text in (md, html):
            self.assertIn("L3 抽中 5 个，完成 5 个", text)
            self.assertIn("D3 5/24", text)
            self.assertIn("样本不足（有效题 5.0/8）", text)
        for payload in (json.dumps(report, ensure_ascii=False), json.dumps(sub, ensure_ascii=False), md, html):
            self.assertNotIn("estimated_ci95_pp", payload)
            self.assertNotIn("抽样误差约", payload)

    def test_ht_totals_and_unweighted_observed_denominator(self):
        a2, a3 = scored_rows(["D4-C1"], "STRONG")
        _, b3 = scored_rows(["D4-C1"], "FAIL")
        b3[0]["episodes"][0]["ep_uid"] = "other"
        a3[0]["episodes"].extend(b3[0]["episodes"])
        report = aggregate_scores(a2, a3, episode_weights={"fixture": 2, "other": 8})
        check = report["checks"]["D4-C1"]
        self.assertEqual((check["n"], check["estimated_points_total"], check["estimated_valid_total"]), (2, 2, 10))
        self.assertEqual(check["weight_sq_sum"], 68)
        self.assertAlmostEqual(check["effective_n"], 100 / 68)
        self.assertEqual(report["dimensions"]["D4"]["effective_n"], check["effective_n"])
        self.assertEqual(check["score_pct"], 20)
        self.assertEqual(report["composite"]["total_valid_checks"], 2)

    def test_large_inverse_weight_cannot_manufacture_observations(self):
        l2, l3 = scored_rows(["D4-C1"], "STRONG")
        _, others = scored_rows(["D4-C1"] * 50, "FAIL")
        others[0]["episodes"][0]["ep_uid"] = "others"
        l3 = [{**l3[0], "episodes": [*l3[0]["episodes"], *others[0]["episodes"]]}]
        report = aggregate_scores(l2, l3, episode_weights={"fixture": 10**12, "others": 1})
        dimension = report["dimensions"]["D4"]
        self.assertEqual(dimension["n"], 51)
        self.assertAlmostEqual(dimension["effective_n"], 1.0)
        self.assertIsNone(dimension["raw_score_pct"])
        self.assertEqual(dimension["credit_score_pct"], 20)

    def test_dimension_capped_subcheck_weights_and_inverse_variance(self):
        for count, expected_score, expected_neff in ((1, 1 / 9, 81 / 2.6), (10, 0.5, 32)):
            with self.subTest(count=count):
                l2, l3 = scored_rows(["D1-C1"] * count)
                _, other = scored_rows(["D1-C2"] * 40, "FAIL")
                other[0]["episodes"][0]["ep_uid"] = "other"
                l3 = [{**l3[0], "episodes": [*l3[0]["episodes"], *other[0]["episodes"]]}]
                dimension = aggregate_scores(l2, l3)["dimensions"]["D1"]
                self.assertEqual(dimension["raw_score_pct"], round(expected_score * 100, 2))
                self.assertAlmostEqual(dimension["effective_n"], expected_neff)

    def test_exact_boundary_survives_equal_noninteger_weights_and_multiple_checks(self):
        cases = [(["D4-C1"] * 8, "D4"), (["D1-C1"] * 3 + ["D1-C2"] * 5, "D1")]
        for ids, dim in cases:
            with self.subTest(dim=dim):
                l2, l3 = scored_rows(ids)
                report = aggregate_scores(l2, l3, episode_weights={"fixture": 1.1})
                self.assertEqual(report["dimensions"][dim]["effective_n"], 8)
                self.assertEqual(report["dimensions"][dim]["raw_score_pct"], 100)


class GraduationContractTests(unittest.TestCase):
    def test_single_dimension_cannot_graduate_or_supply_missing_d2(self):
        l2, l3 = scored_rows(["D4-C1"] * 50)
        report = aggregate_scores(l2, l3)
        self.assertEqual(report["dimensions"]["D4"]["raw_score_pct"], 100)
        self.assertIsNone(report["dimensions"]["D2"]["effective_score"])
        comp = report["composite"]
        self.assertEqual(comp["graduation_status"], "provisional_partial_coverage")
        self.assertEqual(comp["missing_dimensions"], ["D1", "D2", "D3", "D5"])
        self.assertEqual(comp["reliable_dimensions_count"], 1)
        self.assertEqual(comp["final_score_pct"], 20)
        self.assertIn("独立出分 1/5 维", render_profile_markdown(report))
        sub = build_anonymous_submission(report, l2, l3)
        self.assertEqual(sub["capability_profile"]["composite"]["final_score_pct"], 20)
        self.assertEqual(audit_submission_privacy(sub), [])

    def test_fifty_real_checks_and_all_five_dimensions_are_required(self):
        ids = ["D1-C1", "D2-C1", "D3-C1", "D4-C1", "D5-C1"] * 10
        for n in (49, 50):
            l2, l3 = scored_rows(ids[:n], "FAIL")
            report = aggregate_scores(l2, l3, episode_weights={"fixture": 10})
            comp = report["composite"]
            if n == 49:
                self.assertEqual(comp["graduation_status"], "provisional_partial_coverage")
                self.assertEqual(comp["final_score_pct"], 0.0)
            else:
                self.assertEqual(comp["graduation_status"], "graduated")
                self.assertEqual(comp["final_score_pct"], 0.0)

    def test_html_suppresses_unscored_number_and_rating(self):
        l2, l3 = scored_rows([])
        for degraded in (False, True):
            report = aggregate_scores(l2, l3, capture_degraded_override=degraded)
            html = render_html({"report": report, "card": {}, "clients": [], "months": [],
                                "cond_deleg": {}, "ai_select": {}})
            self.assertIn('class="big-score">未评分', html)
            self.assertNotIn("0.0<span>/ 100", html)
            self.assertNotIn("AI 协作入门者", html)
            self.assertNotIn("全部落在窄带", html)

    def test_seven_correct_remain_ahead_of_eight_wrong(self):
        seven = aggregate_scores(*scored_rows(["D4-C1"] * 7))
        eight = aggregate_scores(*scored_rows(["D4-C1"] * 8, "FAIL"))
        self.assertIsNone(seven["dimensions"]["D4"]["raw_score_pct"])
        self.assertEqual(seven["dimensions"]["D4"]["credit_score_pct"], 100)
        self.assertEqual(seven["composite"]["final_score_pct"], 20)
        self.assertEqual(eight["dimensions"]["D4"]["raw_score_pct"], 0)
        self.assertEqual(eight["composite"]["final_score_pct"], 0)

    def test_web_source_gap_cannot_remove_a_dimension_from_the_mean(self):
        l2, l3 = scored_rows(["D4-C1"] * 8)
        l3 = [{**l3[0], "source_blind_spots": ["d5_projects_or_custom_instructions_not_in_export"]}]
        report = aggregate_scores(l2, l3)
        self.assertEqual(report["coverage"]["d5_blind_spot_sessions"], 1)
        self.assertEqual(report["composite"]["blind_spot_dimensions"], [])
        self.assertEqual(report["composite"]["final_score_pct"], 20)
        self.assertEqual(report["dimensions"]["D1"]["credit_score_pct"], 0)
        self.assertEqual(report["dimensions"]["D5"]["credit_score_pct"], 0)
        self.assertIsNone(report["dimensions"]["D5"]["raw_score_pct"])
        self.assertEqual(report["dimensions"]["D5"]["fail"], 0)
        self.assertFalse(report["dimensions"]["D5"]["source_blind_spot"])
        self.assertEqual(report["composite"]["total_valid_checks"], 8)

    def test_execution_gate_on_each_phase_and_capture_priority(self):
        l2, l3 = scored_rows(["D4-C1"] * 8)
        for failed, l3_ratio, status, score in (
            (3, 0.30, "provisional_partial_coverage", 20),
            (4, 0.30, "execution_degraded_unscored", None),
            (3, 0.30000001, "execution_degraded_unscored", None),
        ):
            with self.subTest(l2_failed=failed, l3_ratio=l3_ratio):
                execution = {"l2_failed_sessions": failed, "l2_requested_sessions": 10,
                             "l3_execution_gap_ratio": l3_ratio}
                report = aggregate_scores(l2, l3, execution_meta=execution)
                self.assertEqual(report["coverage"]["execution"]["l2_failure_ratio"], failed / 10)
                self.assertEqual(report["coverage"]["execution_degraded"], score is None)
                self.assertEqual(report["composite"]["graduation_status"], status)
                self.assertEqual(report["composite"]["final_score_pct"], score)
                degraded = aggregate_scores(l2, l3, execution_meta=execution, capture_degraded_override=True)
                self.assertEqual(degraded["composite"]["graduation_status"], "capture_degraded_unscored")
