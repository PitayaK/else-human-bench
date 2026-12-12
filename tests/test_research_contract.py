import json
import unittest
from pathlib import Path

from semantic.research_contract import normalize_public_model, public_label, validate_research_submission
from semantic.submission import CANONICAL_CLIENTS, audit_submission_privacy


FIXTURES = Path(__file__).parent / "fixtures" / "research"
EXECUTION_COVERAGE_CASES = (
    ("l2", ("sampled_sessions", "completed_sessions", "total_scorable_sessions"),
     ("l2_requested_sessions", "l2_completed_sessions", "l2_failed_sessions", "l2_failure_ratio")),
    ("l3", ("selected_episodes", "completed_episodes", "eligible_episodes"),
     ("l3_selected_episodes", "l3_completed_episodes", "l3_failed_episodes", "l3_execution_gap_ratio")),
)


def read_sample(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


class ResearchContractTests(unittest.TestCase):
    def test_shared_examples_distinguish_a_zero_from_missing(self):
        for name in ("complete", "partial", "provisional", "execution_degraded"):
            record = read_sample(name)
            with self.subTest(name=name):
                validate_research_submission(record)
                self.assertEqual(audit_submission_privacy(record), [])
        partial = read_sample("partial")
        self.assertEqual(partial["capability_profile"]["dimensions"]["D3"]["raw_score_pct"], 0)
        self.assertIsNone(partial["capability_profile"]["dimensions"]["D1"]["raw_score_pct"])
        self.assertIsNone(partial["capability_profile"]["dimensions"]["D5"]["credit_score_pct"])
        self.assertIsNone(partial["telemetry_m_summary"]["M1"]["token_usage"]["total_tokens"])
        complete = read_sample("complete")
        self.assertRegex(complete["submission_meta"]["install_dedup_hash"], r"^[0-9a-f]{64}$")
        provisional = read_sample("provisional")["capability_profile"]
        self.assertIsNone(provisional["dimensions"]["D4"]["raw_score_pct"])
        self.assertEqual(provisional["dimensions"]["D4"]["credit_score_pct"], 87.5)
        self.assertEqual(provisional["composite"]["final_score_pct"], 17.5)

    def test_schema_errors_do_not_echo_private_input(self):
        record = read_sample("complete")
        record["telemetry_m_summary"]["M1"]["fixture-secret@example.test"] = 1
        with self.assertRaisesRegex(ValueError, r"Undeclared field at submission\.telemetry_m_summary\.M1$"):
            validate_research_submission(record)

    def test_l3_sampling_unit_and_cap_follow_the_design_version(self):
        record = read_sample("complete")
        versions = record["submission_meta"]["bench_versions"]
        episodes = record["capability_profile"]["coverage"]["sampling"]["episodes"]
        for legacy in (1, 2, 3):
            versions["sampling_design_version"] = legacy
            validate_research_submission(record)
        episodes["unit"] = "decision_point"
        with self.assertRaisesRegex(ValueError, r"sampling\.episodes\.unit$"):
            validate_research_submission(record)
        versions["sampling_design_version"] = 4
        validate_research_submission(record)
        for unit, limit in (("decision_point", 520), ("work_arc", None)):
            episodes.update(unit=unit, limit=limit)
            validate_research_submission(record)
        episodes["limit"] = episodes["selected_episodes"] - 1
        with self.assertRaisesRegex(ValueError, r"sampling\.episodes\.limit$"):
            validate_research_submission(record)
        del episodes["limit"]
        del episodes["unit"]
        with self.assertRaisesRegex(ValueError, r"sampling\.episodes\.unit$"):
            validate_research_submission(record)
        del versions["sampling_design_version"]
        episodes["limit"] = None
        with self.assertRaisesRegex(ValueError, r"sampling\.episodes\.unit$"):
            validate_research_submission(record)

    def test_decision_point_failures_preserve_the_coverage_gate(self):
        record = read_sample("execution_degraded")
        record["submission_meta"]["bench_versions"]["sampling_design_version"] = 4
        coverage = record["capability_profile"]["coverage"]
        coverage["sampling"]["episodes"].update(unit="decision_point", limit=12)
        validate_research_submission(record)
        coverage["execution"]["l3_failed_episodes"] -= 1
        with self.assertRaisesRegex(ValueError, "Inconsistent execution counts"):
            validate_research_submission(record)

    def test_sampling_v5_requires_a_counting_unit_and_honors_the_cap(self):
        record = read_sample("complete")
        record["submission_meta"]["bench_versions"].update(
            l2_spec_version="3.1", l3_rubric_version="3.1", scoring_version="4.1", sampling_design_version=5)
        episodes = record["capability_profile"]["coverage"]["sampling"]["episodes"]
        with self.assertRaisesRegex(ValueError, r"sampling\.episodes\.unit$"):
            validate_research_submission(record)
        for unit in ("work_arc", "decision_point"):
            episodes.update(unit=unit, limit=episodes["selected_episodes"])
            validate_research_submission(record)
            episodes["limit"] -= 1
            with self.assertRaisesRegex(ValueError, r"sampling\.episodes\.limit$"):
                validate_research_submission(record)

    def test_inconsistent_counts_and_nonfinite_numbers_are_rejected(self):
        for group, field, value in (
            ("checks", "weighted_fail", 1),
            ("checks", "weighted_strong", float("nan")),
            ("checks", "weighted_strong", 9),
            ("checks", "weight_sq_sum", 39),
            ("checks", "weight_sq_sum", 401),
            ("checks", "weight_sq_sum", None),
            ("sampling", "completed_sessions", 49),
        ):
            record = read_sample("complete")
            profile = record["capability_profile"]
            target = profile["checks"]["D1-C1"] if group == "checks" else profile["coverage"]["sampling"]
            target[field] = value
            with self.subTest(group=group, field=field), self.assertRaises(ValueError):
                validate_research_submission(record)

    def test_empty_legacy_checks_can_leave_moments_unknown(self):
        record = read_sample("complete")
        check = record["capability_profile"]["checks"]["D1-C2"]
        check.update(weight_sq_sum=None, weighted_strong=None, weighted_basic=None, weighted_fail=None)
        validate_research_submission(record)
        check["strong"] = 1
        with self.assertRaisesRegex(ValueError, r"checks\.D1-C2"):
            validate_research_submission(record)

    def test_graduation_and_every_displayed_number_are_recomputed(self):
        for path, value in (
            (("composite", "final_score_pct"), 46.70),
            (("composite", "graduation_status"), "provisional_partial_coverage"),
            (("composite", "reliable_dimensions_count"), 4),
            (("composite", "blind_spot_dimensions"), ["D2"]),
            (("dimensions", "D1", "raw_score_pct"), 99),
            (("dimensions", "D2", "credit_score_pct"), 49),
            (("dimensions", "D3", "raw_score_pct"), None),
            (("dimensions", "D4", "effective_n"), 9.01),
            (("coverage", "capture_degraded"), True),
            (("coverage", "execution_degraded"), True),
        ):
            record = read_sample("complete")
            node = record["capability_profile"]
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, r"\.".join(path)):
                validate_research_submission(record)

    def test_capped_weight_and_inverse_variance_with_unequal_check_sizes(self):
        for strong, neff, d1_score, overall in ((1, 81 / 2.6, 11.11, 19.72), (10, 32, 50, 27.5)):
            record = read_sample("provisional")
            profile = record["capability_profile"]
            profile["checks"]["D1-C1"].update(strong=strong, weighted_strong=strong, weight_sq_sum=strong)
            profile["checks"]["D1-C2"].update(fail=40, weighted_fail=40, weight_sq_sum=40)
            profile["dimensions"]["D1"].update(effective_n=neff, raw_score_pct=d1_score, credit_score_pct=d1_score)
            profile["composite"].update(reliable_dimensions_count=1, final_score_pct=overall)
            with self.subTest(strong=strong):
                validate_research_submission(record)

    def test_weighted_behaviors_require_matching_keys_and_nonnegative_inverse_probability_mass(self):
        for group, path, value in (
            ("actor_attribution_counts", ("global", "human_authored"), 49),
            ("episode_stage_counts", ("S2",), None),
            ("event_type_counts", ("framing_request",), 0),
            ("event_arc_counts", ("decision_fork",), 9),
            ("event_arc_counts", ("constrained_change",), 1),
        ):
            record = read_sample("complete")
            node = record["capability_profile"][f"weighted_{group}"]
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(group=group, path=path), self.assertRaisesRegex(ValueError, f"weighted_{group}"):
                validate_research_submission(record)
        record = read_sample("complete")
        del record["capability_profile"]["weighted_episode_stage_counts"]["S2"]
        with self.assertRaisesRegex(ValueError, "weighted_episode_stage_counts"):
            validate_research_submission(record)

    def test_failure_rates_use_conserved_counts_and_exact_30_percent_boundary(self):
        for prefix, sampling_keys, labels in EXECUTION_COVERAGE_CASES:
            record = read_sample("provisional")
            profile = record["capability_profile"]
            execution = profile["coverage"]["execution"]
            sampling = profile["coverage"]["sampling"]
            sampling = sampling if prefix == "l2" else sampling["episodes"]
            sampling.update(zip(sampling_keys, (10, 7, 10)))
            execution.update(zip(labels, (10, 7, 3, 0.3)))
            with self.subTest(prefix=prefix):
                validate_research_submission(record)
                execution[labels[2]] = 4
                with self.assertRaisesRegex(ValueError, "Inconsistent execution counts"):
                    validate_research_submission(record)
                execution[labels[1]] = 6
                sampling[sampling_keys[1]] = 6
                with self.assertRaisesRegex(ValueError, labels[3]):
                    validate_research_submission(record)
                execution[labels[3]] = 0.4
                with self.assertRaisesRegex(ValueError, "coverage.execution_degraded"):
                    validate_research_submission(record)
                profile["coverage"]["execution_degraded"] = True
                with self.assertRaisesRegex(ValueError, "composite.graduation_status"):
                    validate_research_submission(record)
                profile["composite"]["graduation_status"] = "execution_degraded_unscored"
                with self.assertRaisesRegex(ValueError, "composite.final_score_pct"):
                    validate_research_submission(record)
                profile["composite"]["final_score_pct"] = None
                validate_research_submission(record)

    def test_missing_execution_counts_use_sampling_and_preserve_the_gate(self):
        for stage, sampling_keys, _ in EXECUTION_COVERAGE_CASES:
            with self.subTest(stage=stage):
                record = read_sample("provisional")
                profile = record["capability_profile"]
                coverage = profile["coverage"]
                sampling = coverage["sampling"] if stage == "l2" else coverage["sampling"]["episodes"]
                coverage["execution"] = {}
                sampling.update(zip(sampling_keys, (10, 7, 10)))
                validate_research_submission(record)
                sampling[sampling_keys[1]] = 6
                with self.assertRaisesRegex(ValueError, r"coverage\.execution_degraded$"):
                    validate_research_submission(record)
                coverage["execution_degraded"] = True
                profile["composite"].update(graduation_status="execution_degraded_unscored", final_score_pct=None)
                validate_research_submission(record)

        record = read_sample("provisional")
        coverage = record["capability_profile"]["coverage"]
        coverage["sampling"]["episodes"].update(selected_episodes=0, completed_episodes=0)
        coverage["execution"].update(l3_selected_episodes=None, l3_completed_episodes=0, l3_failed_episodes=None)
        validate_research_submission(record)
        coverage["execution"]["l3_execution_gap_ratio"] = 0.1
        with self.assertRaisesRegex(ValueError, r"coverage\.execution\.l3_execution_gap_ratio$"):
            validate_research_submission(record)

    def test_conflicting_execution_and_sampling_counts_identify_the_field(self):
        for key, value in (
            ("l2_requested_sessions", 0),
            ("l2_completed_sessions", 1),
            ("l3_selected_episodes", 0),
            ("l3_completed_episodes", 1),
        ):
            record = read_sample("provisional")
            record["capability_profile"]["coverage"]["execution"] = {key: value}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, rf"coverage\.execution\.{key}$"):
                validate_research_submission(record)

    def test_snapshot_gap_has_priority_and_source_blind_spots_do_not_dilute_scores(self):
        record = read_sample("execution_degraded")
        profile = record["capability_profile"]
        cov = profile["coverage"]
        cov.update(capture_degraded=True, evidence_gap_ratio=0.4)
        cov["full_snapshot_gap_stats"].update(gap_turns=8, total_turns=20)
        with self.assertRaisesRegex(ValueError, "composite.graduation_status"):
            validate_research_submission(record)
        profile["composite"]["graduation_status"] = "capture_degraded_unscored"
        validate_research_submission(record)

        record = read_sample("provisional")
        profile = record["capability_profile"]
        profile["dimensions"]["D5"].update(source_blind_spot=True, credit_score_pct=None)
        profile["composite"].update(blind_spot_dimensions=["D5"], final_score_pct=21.88)
        validate_research_submission(record)

    def test_m1_is_required_and_client_aggregation_has_only_canonical_keys(self):
        record = read_sample("complete")
        telemetry = record["telemetry_m_summary"]
        m1 = telemetry.pop("M1")
        with self.assertRaisesRegex(ValueError, r"Missing required field at submission\.telemetry_m_summary$"):
            validate_research_submission(record)
        telemetry["M1"] = m1
        m1["by_client"] = {label: {"sessions": 0, "human_turns": None} for label in CANONICAL_CLIENTS | {"other"}}
        validate_research_submission(record)
        m1["by_client"]["unlisted"] = {"sessions": 1, "human_turns": 1}
        with self.assertRaisesRegex(ValueError, r"M1\.by_client$"):
            validate_research_submission(record)

    def test_public_models_normalize_wrappers_effort_and_unattributed_usage(self):
        for value, normalized in (
            ("gpt-5.6-sol:effort=low", ("gpt-5.6-sol", "low")),
            ("anthropic/claude-sonnet-4-6", ("claude-sonnet-4-6", None)),
            ("claude_cli:Haiku:effort=xhigh", ("haiku", "xhigh")),
            ("codex_cli:openai/gpt-6.8:effort=high", ("gpt-6.8", "high")),
            ("google/gemini-next", ("gemini-next", None)),
            ("未能归属到具体模型", ("unattributed", None)),
            ("unattributed", ("unattributed", None)),
            ("unknown", (None, None)),
            ("team@sample.example", ("other", None)),
            ("/home/sample/model", ("other", None)),
            ("anthropic/private/path", ("other", None)),
            ("00000000-0000-4000-8000-000000000001", ("other", None)),
            ("openai/sk-proj-fixturesyntheticcredential", ("other", None)),
        ):
            with self.subTest(value=value):
                self.assertEqual(normalize_public_model(value), normalized)
                self.assertEqual(public_label(value, "model"), normalized[0])
        self.assertEqual(public_label("claude_code", "host"), "claude_code")
        self.assertIsNone(public_label("unknown", "host"))
