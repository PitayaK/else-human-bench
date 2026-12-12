"""Numerical checks on synthetic threshold counterexamples only."""
from collections import Counter
from itertools import combinations
from statistics import mean
import unittest

from scripts.check_dimension_thresholds import (
    credit_score, draw, exact_same_count, frame_for, qualifies, threshold_summary,
)
from scripts.stress_sampling import replay
from semantic.sampler import _systematic_indices


class DimensionThresholdTests(unittest.TestCase):
    def test_same_draw_and_credit_as_production(self):
        frame = frame_for("sparse")
        estimates = draw(frame, "stress-0")["production"]
        production_total, _ = replay(frame, "stress-0", 140, 555)
        self.assertEqual(round(credit_score(estimates, 5), 2), production_total)
        self.assertEqual(estimates["D5"], (2, 0.5, 1))
        self.assertAlmostEqual(credit_score(estimates, 4), 45)
        self.assertAlmostEqual(credit_score(estimates, 8), 42.5)
        self.assertFalse(qualifies(7.9999999, 8))
        self.assertTrue(qualifies(7.999999999999999, 8))

    def test_hidden_and_observed_zero_are_different(self):
        samples = [{"D5": (0, None, 0)}, {"D5": (5, 0, 5)}]
        full = {"D5": (48, 0.5, 48)}
        low = threshold_summary(samples, full, 4)
        high = threshold_summary(samples, full, 8)
        self.assertEqual(low["dimensions"]["D5"]["shown"], 1)
        self.assertEqual(low["dimensions"]["D5"]["p90_abs_error_when_shown_pp"], 50)
        self.assertEqual(high["dimensions"]["D5"]["shown"], 0)
        self.assertIsNone(high["dimensions"]["D5"]["p90_abs_error_when_shown_pp"])
        self.assertEqual(high["bias_pp"], -50)
        self.assertEqual(high["joint_within_3_and_7"], 0)

    def test_identical_sessions_with_more_questions_cross_gate_first(self):
        paired = draw(frame_for("same_sessions"), "stress-0")["production"]
        self.assertAlmostEqual(paired["D1"][1], paired["D5"][1])
        self.assertEqual(paired["D1"][2], paired["D5"][2])
        self.assertAlmostEqual(paired["D1"][0], 1.5 * paired["D5"][0])

    def test_same_population_size_and_scores_different_concentration(self):
        refs = [draw(frame_for(name), "ref", census=True)["production"]["D5"]
                for name in ("spread48", "grouped48")]
        self.assertEqual(refs, [(48, 0.5, 48), (48, 0.5, 12)])
        gaps = [mean(pair) - 50 for pair in combinations([0, 50, 50, 100] * 3, 2)]
        exact = exact_same_count(8, 4)
        self.assertEqual(exact["draws"], len(gaps))
        self.assertEqual(exact["within_7"], sum(abs(x) <= 7 for x in gaps))
        self.assertAlmostEqual(exact["rmse_pp"], mean(x*x for x in gaps)**0.5)

    def test_spacing_maintains_positive_uniform_marginal_probabilities(self):
        for size in range(1, 18):
            for count in range(1, size + 1):
                coverage = Counter()
                for offset in range(size):
                    picked = _systematic_indices(size, count, offset)
                    self.assertEqual(len(set(picked)), count)
                    coverage.update(picked)
                self.assertEqual(coverage, Counter(dict.fromkeys(range(size), count)))

    def test_dense_comparison_changes_only_the_method_leaf(self):
        arms = draw(frame_for("dense"), "stress-0", spread=True)
        a, b = arms["production"], arms["uniform_control"]
        for code in ("D1", "D2", "D3", "D4"):
            self.assertEqual(a[code], b[code])
        # With the same draw count, different months carry different L2 weights.
        # The two realized Kish values need not be identical.
        for arm in (a, b):
            self.assertGreater(arm["D5"][0], 146)
            self.assertLessEqual(arm["D5"][0], 147)
        self.assertEqual(a["D5"][2], 140)
        self.assertLess(b["D5"][2], a["D5"][2])
