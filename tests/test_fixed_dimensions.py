"""Synthetic counterexamples for scoring v4 and backward-compatible v3 exports."""
from copy import deepcopy
import math
import unittest

from scripts.build_report import render_html
from semantic.scoring import aggregate_scores, credit_factor, dimension_status_description, render_profile_markdown
from semantic.research_contract import validate_research_submission
from semantic.submission import build_research_submission, render_submission_preview
from tests.test_research_contract import read_sample


def evaluation(fifth_weights, *, web=True, override=None):
    """Each nonempty dimension has an observed score of 80%, at varying effective N."""
    weights = [4, 3, 1, 2, 2, 2, 2, 2, 2]  # sum=20, sum squares=50, effective N=8
    rows = []
    for dim, group in enumerate([weights] * 4 + [fifth_weights], 1):
        for i, weight in enumerate(group):
            rows.append({"ep_uid": f"unit-{dim}-{i}", "inclusion_weight": weight, "checks": [
                {"check_id": f"D{dim}-C1", "target": "draft", "verdict": "FAIL" if i == 0 else "STRONG",
                 "actor_attribution": "human_authored"}]})
    key = ["chatgpt" if web else "codex", "fiction"]
    l2 = [{"session_key": key, "episodes": [{"u_start": 1, "u_end": len(rows), "stage": "S4"}]}]
    gaps = ["d5_projects_or_custom_instructions_not_in_export"] if web else []
    l3 = [{"session_key": key, "source_blind_spots": gaps, "episodes": rows}]
    report = aggregate_scores(l2, l3, capture_degraded_override=override)
    return report, l2, l3


class FixedDimensionsTests(unittest.TestCase):
    def test_same_choices_same_five_slots_even_with_web_gaps(self):
        for weights, n, credit, total in [
            ([], 0, 0, 64), ([2, 4 + math.sqrt(7), 4 - math.sqrt(7)], 2, 32, 70.4),
            ([1] * 5, 5, 80, 80),
            ([4, 3, 1, 2, 2, 2, 2, 2, 2], 8, 80, 80),
        ]:
            for web in (True, False):
                with self.subTest(web=web, n=n):
                    report, l2, l3 = evaluation(weights, web=web)
                    d5 = report["dimensions"]["D5"]
                    self.assertAlmostEqual(d5["effective_n"], n)
                    self.assertEqual(d5["credit_score_pct"], credit)
                    self.assertEqual(d5["observed_score_pct"], 80 if n else None)
                    self.assertEqual(d5["raw_score_pct"], 80 if n == 8 else None)
                    self.assertEqual(report["composite"]["final_score_pct"], total)
                    self.assertEqual(report["coverage"]["d5_blind_spot_sessions"], int(web))
                    payload = build_research_submission(report, l2, l3, raw_telemetry={"M1": {}})
                    self.assertEqual(payload["submission_meta"]["bench_versions"]["scoring_version"], "4.1")
                    self.assertNotIn("largest_session_share_pct", str(payload))
                    self.assertNotIn("contributing_sessions", str(payload))
                    if not n:
                        page = render_html({"report": report, "card": {}, "clients": [], "months": [], "cond_deleg": {}})
                        for text in (page, render_profile_markdown(report)):
                            self.assertIn("五维各占 20%", text)
                            self.assertNotIn("盲区不进分母", text)
                            self.assertIn("覆盖折算贡献 0.0%", text)

    def test_no_data_and_capture_gate_are_still_unscored(self):
        self.assertIsNone(aggregate_scores([], [])["composite"]["final_score_pct"])
        self.assertIsNone(evaluation([], override=True)[0]["composite"]["final_score_pct"])

    def test_five_earns_full_credit_while_eight_controls_display(self):
        for n, credit, expected in ((4, 80, 16), (5, 100, 20), (6, 100, 20), (7, 100, 20), (8, 100, 20)):
            for dim in ("D1", "D2", "D3", "D4", "D5"):
                with self.subTest(n=n, dim=dim):
                    l2 = [{"session_key": ["test", "display"], "episodes": []}]
                    l3 = [{"session_key": ["test", "display"], "episodes": [
                        {"ep_uid": f"check-{i}", "checks": [
                            {"check_id": f"{dim}-C1", "target": "a", "verdict": "STRONG",
                             "actor_attribution": "human_authored"}]} for i in range(n)]}]
                    report = aggregate_scores(l2, l3)
                    profile = report["dimensions"][dim]
                    self.assertEqual(profile["credit_score_pct"], credit)
                    self.assertEqual(profile["raw_score_pct"], 100 if n >= 8 else None)
                    self.assertEqual(report["composite"]["final_score_pct"], expected)
                    self.assertEqual(report["composite"]["reliable_dimensions_count"], int(n >= 8))
                    self.assertEqual(report["composite"]["graduation_status"], "provisional_partial_coverage")
                    payload = build_research_submission(report, l2, l3, raw_telemetry={"M1": {}})
                    html = render_html({"report": report, "card": {}, "clients": [], "months": [], "cond_deleg": {}})
                    for text in (render_profile_markdown(report), html, render_submission_preview(payload)):
                        self.assertIn("满 5 足额计入综合分，满 8 才独立展示", text)
                        self.assertEqual("已足额计入综合分" in text, 5 <= n < 8)
                        if 5 <= n < 8:
                            self.assertNotIn("覆盖折算贡献 100.0%", text)

    def test_historical_credit_and_preview_are_unchanged(self):
        report, l2, l3 = evaluation([2, 4 + math.sqrt(7), 4 - math.sqrt(7)])
        for version, semantic_version in (("3.0", "3.0"), ("4.0", "3.1")):
            with self.subTest(version=version):
                previous = deepcopy(report)
                previous.update(scoring_version=version, l2_spec_version=semantic_version,
                                l3_rubric_version=semantic_version)
                previous["composite"].update(final_score_pct=68, raw_score_pct=68)
                previous["dimensions"]["D5"].update(credit_score_pct=20)
                payload = build_research_submission(previous, l2, l3, raw_telemetry={"M1": {}})
                html = render_html({"report": previous, "card": {}, "clients": [], "months": [], "cond_deleg": {}})
                for text in (html, render_profile_markdown(previous), render_submission_preview(payload)):
                    self.assertIn("覆盖折算贡献 20.0%", text)
                    self.assertNotIn("满 5 足额", text)
                payload["capability_profile"]["dimensions"]["D5"]["credit_score_pct"] = 32
                with self.assertRaisesRegex(ValueError, "credit_score_pct"):
                    validate_research_submission(payload)

    def test_credit_and_display_rounding_boundaries_are_distinct(self):
        self.assertEqual(credit_factor(5 - 8 * math.ulp(5)), 1)
        self.assertLess(credit_factor(5 - 9 * math.ulp(5)), 1)
        self.assertEqual(credit_factor(5, "4.0"), 5 / 8)
        self.assertEqual(credit_factor(5, "3.0"), 5 / 8)
        self.assertNotIn("5.0/8", dimension_status_description({"effective_n": 4.999}))
        self.assertIn("5.0/8", dimension_status_description({"effective_n": 5.0}))
        self.assertNotIn("8.0/8", dimension_status_description({"effective_n": 7.999}))

    def test_fully_credited_five_dimensions_can_still_be_provisional(self):
        for last, expected in ((5, "provisional_partial_coverage"), (7, "provisional_partial_coverage"),
                               (8, "graduated")):
            counts = [12, 12, 11, 10, last]  # Always at least 50 actual checks.
            checks = [{"ep_uid": f"{i}-{j}", "checks": [{"check_id": f"D{i}-C1", "target": "x",
                       "verdict": "BASIC", "actor_attribution": "human_authored"}]}
                      for i, count in enumerate(counts, 1) for j in range(count)]
            l3 = [{"session_key": ["test", "all"], "episodes": checks}]
            report = aggregate_scores([], l3)
            self.assertEqual(report["composite"]["final_score_pct"], 50)
            self.assertEqual(report["composite"]["graduation_status"], expected)
            build_research_submission(report, [], l3, raw_telemetry={"M1": {}})

    def test_receiver_rejects_legacy_exemption_in_new_scores(self):
        old = read_sample("provisional")
        profile = old["capability_profile"]
        profile["dimensions"]["D5"].update(source_blind_spot=True, credit_score_pct=None)
        profile["composite"].update(blind_spot_dimensions=["D5"], final_score_pct=21.88)
        validate_research_submission(old)
        new = deepcopy(old)
        versions = new["submission_meta"]["bench_versions"]
        versions.update(l2_spec_version="3.1", l3_rubric_version="3.1", scoring_version="4.0")
        with self.assertRaisesRegex(ValueError, "source_blind_spot"):
            validate_research_submission(new)
        versions.update(scoring_version="3.0")
        with self.assertRaisesRegex(ValueError, "l2_spec_version"):
            validate_research_submission(new)
        report, l2, l3 = evaluation([])
        good = build_research_submission(report, l2, l3, raw_telemetry={"M1": {}})
        for value in (None, 0.01, 80):
            bad = deepcopy(good)
            bad["capability_profile"]["dimensions"]["D5"]["credit_score_pct"] = value
            with self.assertRaisesRegex(ValueError, "credit_score_pct"):
                validate_research_submission(bad)

    def test_largest_session_weight_uses_question_caps_and_inclusion_weights(self):
        def row(key, cid, weights):
            return {"session_key": ["fixture", key], "episodes": [
                {"ep_uid": f"{key}-{i}", "inclusion_weight": weight,
                 "checks": [{"check_id": cid, "verdict": "BASIC"}]} for i, weight in enumerate(weights)]}
        d = aggregate_scores([], [row("a", "D5-C1", [1]*16), row("b", "D5-C2", [2]*8)])["dimensions"]
        self.assertEqual(d["D5"]["largest_session_share_pct"], 50)
        self.assertIsNone(d["D1"]["largest_session_share_pct"])
        d = aggregate_scores([], [row("a", "D4-C1", [3]), row("b", "D4-C1", [1])])["dimensions"]
        self.assertEqual(d["D4"]["largest_session_share_pct"], 75)
