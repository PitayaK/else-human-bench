import unittest

from scripts.build_report import render_html
from semantic.scoring import aggregate_scores, render_profile_markdown


class RevisedReportDisplayTests(unittest.TestCase):
    def test_sampling_version_is_shown_only_when_recorded(self):
        cases = [
            (None, "抽样口径未记录"),
            ({"max_sessions": 100, "stratification": ["month", "depth_bucket"]}, "抽样口径未记录"),
            ({"sampling_design_version": 2}, "抽样口径 v2"),
        ]
        for sampling, label in cases:
            with self.subTest(sampling=sampling):
                report = aggregate_scores([], [], sampling_meta=sampling)
                page = render_html({"report": report, "card": {}, "clients": [], "months": [], "cond_deleg": {}})
                self.assertIn(label, page)
                self.assertIn(label, render_profile_markdown(report))

    def test_missing_raw_score_is_distinct_from_observed_zero(self):
        episodes = [
            {"ep_uid": f"d4-{index}", "checks": [{"check_id": "D4-C1", "verdict": "STRONG"}]}
            for index in range(3)
        ] + [
            {"ep_uid": f"d3-{index}", "checks": [{"check_id": "D3-C1", "verdict": "FAIL"}]}
            for index in range(8)
        ]
        report = aggregate_scores([], [{"session_key": ["codex", "fictional"], "episodes": episodes}])
        page = render_html({
            "report": report, "card": {}, "clients": [], "months": [], "cond_deleg": {},
        })
        self.assertIn("样本不足（有效题 3.0/8）", page)
        self.assertIn('<span class="dim-score">0.0%</span>', page)
        self.assertIn("样本进度折算综合分", page)
        self.assertNotIn('<div class="scale-ticks">', page)

    def test_l3_coverage_reports_the_recorded_sampling_unit(self):
        for unit, label in ((None, "工作弧"), ("work_arc", "工作弧"), ("decision_point", "决策点")):
            with self.subTest(unit=unit):
                episodes = {"total_episodes": 12, "eligible_episodes": 10, "selected_episodes": 8,
                            "completed_episodes": 7}
                if unit is not None:
                    episodes["unit"] = unit
                report = aggregate_scores(
                    [], [], sampling_meta={"episodes": episodes},
                    execution_meta={"l3_selected_episodes": 8, "l3_completed_episodes": 7,
                                    "l3_failed_episodes": 1},
                )
                page = render_html({"report": report, "card": {}, "clients": [], "months": [], "cond_deleg": {}})
                for output in (page, render_profile_markdown(report)):
                    self.assertIn(f"可评{label}", output)
                    self.assertIn(f"L3 失败 1 个{label}", output)
