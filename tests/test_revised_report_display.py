import unittest

from scripts.build_report import render_html
from semantic.scoring import aggregate_scores


class RevisedReportDisplayTests(unittest.TestCase):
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
