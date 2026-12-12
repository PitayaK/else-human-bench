"""Fictional L2 sampling populations. D5 clues describe coverage without changing the draw."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from semantic import pipeline, subagent_bridge
from semantic.repeated_inputs import index_repeated_inputs
from semantic.sampler import plan_semantic_sample
from semantic.submission import build_research_submission
from tests.test_sampler_and_weighting import _make_session
from tests.test_two_stage_pipeline import FixedTwoPassJudge


def population(n):
    return [_make_session("fixture", f"private-{i}", turns=1) for i in range(n)]


class SessionCueBalanceTests(unittest.TestCase):
    def test_partial_cue_coverage_never_changes_selected_sessions_or_weights(self):
        rows = population(12)
        keys = [f"fixture:private-{i}" for i in range(12)]
        for q in (1, 3, 9):
            for seed in ("anchor-a", "anchor-b", "anchor-c"):
                baseline = plan_semantic_sample(rows, max_sessions=q, salt=seed)
                for h in range(1, 12):
                    cues = set(keys[:h])
                    plan = plan_semantic_sample(rows, max_sessions=q, salt=seed, d5_cues=cues)
                    self.assertEqual(plan.selected_sessions, baseline.selected_sessions)
                    self.assertEqual(plan.session_weights, baseline.session_weights)
                    cell, = plan.metadata["strata"]
                    self.assertEqual(cell["d5_cue_population"], h)
                    self.assertEqual(cell["d5_cue_selected"], len(cues & plan.session_weights.keys()))

    def test_homogeneous_or_full_cells_preserve_original_roster(self):
        rows = population(14)
        keys = {f"fixture:private-{i}" for i in range(14)}
        for cues, cap in ((set(), 5), (keys, 5), ({"fixture:private-1"}, 14)):
            no_cue = plan_semantic_sample(rows, max_sessions=cap, salt="hold")
            plan = plan_semantic_sample(rows, max_sessions=cap, salt="hold", d5_cues=cues)
            self.assertEqual(plan.selected_sessions, no_cue.selected_sessions)
            self.assertEqual(plan.session_weights, no_cue.session_weights)
            cell, = plan.metadata["strata"]
            self.assertEqual(cell["d5_cue_population"], len(cues))
            self.assertEqual(cell["d5_cue_selected"], len(plan.session_weights.keys() & cues))

    def test_counts_use_only_eligible_roster_and_preserve_pooled_cells(self):
        rows = [_make_session("fixture", f"private-{m}-{n}", turns=n, month=f"2026-{m:02d}")
                for m in range(1, 8) for n in (1, 3, 9, 26)]
        rows.append(_make_session("fixture", "hidden", metadata_only=True))
        cues = {f"fixture:private-{m}-3" for m in range(1, 8)} | {"fixture:hidden", "absent"}
        for cap in (1, 3, 12, 20, 28):
            previous = plan_semantic_sample(rows, max_sessions=cap)
            plan = plan_semantic_sample(rows, max_sessions=cap, d5_cues=cues)
            again = plan_semantic_sample(rows[::-1], max_sessions=cap, d5_cues=cues)
            self.assertEqual(plan.selected_sessions, again.selected_sessions)
            self.assertEqual(plan.session_weights, again.session_weights)
            strata = plan.metadata["strata"]
            self.assertEqual(strata, again.metadata["strata"])
            self.assertEqual(sum(row["d5_cue_population"] for row in strata), 7)
            self.assertEqual(sum(row["d5_cue_selected"] for row in strata), len(plan.session_weights.keys() & cues))
            for old, new in zip(previous.metadata["strata"], strata, strict=True):
                self.assertEqual({key: new[key] for key in old}, old)
            self.assertEqual(len(plan.selected_sessions), cap)
            self.assertAlmostEqual(sum(plan.session_weights.values()), 28)
            self.assertNotIn("private-", json.dumps(plan.metadata))
            self.assertNotIn("Turn 1 request", json.dumps(plan.metadata))

    def test_cli_and_gui_share_one_index_and_keep_cues_local(self):
        rows = population(8)
        for i, row in enumerate(rows):
            turn, = row["turns"]
            turn.update(timestamp=f"2026-06-15T10:{i:02d}:00Z", event_id=f"event-{i}")
        telemetry = {"M1": {}, "M5": {"cross_session_handoff_ratio": {"by_session": {
            "fixture/private-0": {"human_specified_handoff_document": 1},
            "fixture/private-1": {"human_specified_handoff_document": 1},
        }}}}
        with TemporaryDirectory() as root:
            path = Path(root)
            (path / "canonical_sessions.jsonl").write_text("".join(json.dumps(s) + "\n" for s in rows))
            (path / "raw_telemetry.json").write_text(json.dumps(telemetry))
            with patch.object(subagent_bridge, "index_repeated_inputs", side_effect=AssertionError("preflight index")), \
                    patch.object(subagent_bridge, "detect_available_harnesses", return_value=[]):
                preview = subagent_bridge.preflight_snapshot(path)
            self.assertEqual(preview["scorable_sessions"], 8)
            with patch.object(pipeline, "index_repeated_inputs", wraps=index_repeated_inputs) as build_index:
                bundle = pipeline.evaluate_snapshot(path, path / "cli", FixedTwoPassJudge(),
                                                    max_sessions=4, sample_seed=91, workers=1)
                build_index.assert_called_once()
            with patch.object(subagent_bridge, "index_repeated_inputs", wraps=index_repeated_inputs) as build_index:
                gui = subagent_bridge.export_l2_shards(path, path / "gui", judge_model="fixture",
                                                        max_sessions=4, sample_seed=91)
                build_index.assert_called_once()
            report = bundle["score_report"]
            self.assertEqual(report["sampling"]["strata"], gui["sampling_meta"]["strata"])
            cell, = report["sampling"]["strata"]
            self.assertEqual(cell["d5_cue_population"], 2)
            self.assertEqual(cell["d5_cue_selected"], len(
                {"fixture:private-0", "fixture:private-1"} & gui["session_weights"].keys()))
            cli_keys = {":".join(s["session_key"]) for s in bundle["l2_sessions"]}
            self.assertEqual(cli_keys, set(gui["session_weights"]))
            self.assertEqual(set(gui["session_weights"].values()), {2.0})
            self.assertEqual(report["dimensions"]["D5"]["n"], 0)
            package = build_research_submission(report, bundle["l2_sessions"], bundle["l3_sessions"],
                                                raw_telemetry=telemetry)
            self.assertNotIn("d5_cue", json.dumps(package))
            self.assertNotIn("private-", json.dumps(package))
