"""Offline L2 window accounting, full authored text, and local over-limit audit."""
import json
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from semantic.cache import SemanticCache
from semantic.context_builder import PriorEvidence, SessionView, TurnView
from semantic.l2_segmenter import L2_SYSTEM_PROMPT, plan_l2_windows, segment_session, valid_l2_episodes
from semantic.llm_client import (
    CODEX_INPUT_CHAR_LIMIT,
    LLMBackend,
    LLMCallResult,
    NonRetryableLLMError,
    _validation_retry_prompt,
    codex_request_text,
)
from semantic.pipeline import evaluate_session_views
from tests.semantic_fixtures import scripted_checks
from semantic.subagent_bridge import export_l2_shards, import_l2_and_export_l3, import_l3_and_score


def make_view(texts):
    return SessionView("synthetic", "budget", [
        TurnView(i, f"event-{i}", None, text, "complete", "scorable") for i, text in enumerate(texts, 1)
    ])


class RecordingJudge(LLMBackend):
    model_id = "budget-fixture"
    backend_name = "budget-fixture"

    def __init__(self):
        self.inputs = []

    def _call_once(self, *, system_prompt, user_prompt, schema, schema_name):
        if schema_name != "l2_segmentation":
            raise AssertionError("Fixture should only trigger L2")
        self.inputs.append(user_prompt)
        indices = json.loads(re.search(r"window_turn_indices=(\[[0-9, ]+\])", user_prompt)[1])
        payload = {"episodes": [{"u_start": indices[0], "u_end": indices[-1], "stage": "S1",
                                 "goal_summary": "Planning", "is_sim": False, "events": []}]}
        return LLMCallResult(payload, self.backend_name, self.model_id, 1)


class L2CharacterBudgetTests(unittest.TestCase):
    def test_fewer_than_40_large_turns_split_and_keep_all_main_text_and_overlap(self):
        texts = [str(i) + ("x" * 132_000) + f" finish {i}" for i in range(9)]
        view = make_view(texts)
        runs = plan_l2_windows(view)
        windows = runs[0]["windows"]
        self.assertGreater(len(windows), 1)
        covered = set()
        for w in windows:
            self.assertEqual(w["request_chars"], len(codex_request_text(L2_SYSTEM_PROMPT, w["prompt"])))
            self.assertLessEqual(w["request_chars"], CODEX_INPUT_CHAR_LIMIT)
            if covered:
                self.assertTrue(covered.intersection(w["indices"]))
                self.assertTrue(set(w["indices"]) - covered)
            for i in w["indices"]:
                self.assertIn(texts[i - 1], w["prompt"])
            covered.update(w["indices"])
        self.assertEqual(covered, set(range(1, 10)))
        be = RecordingJudge()
        self.assertTrue(valid_l2_episodes(view, segment_session(view, be)["episodes"]))
        self.assertEqual(be.inputs, [w["prompt"] for w in windows])

    def test_interrupted_session_reuses_only_an_intact_checkpoint_for_the_same_window(self):
        class InterruptedJudge(RecordingJudge):
            def _call_once(self, **kwargs):
                if self.inputs:
                    self.inputs.append(kwargs["user_prompt"])
                    raise NonRetryableLLMError("fixture interruption")
                return super()._call_once(**kwargs)

        texts = [f"Turn {i}: check the draft." for i in range(61)]
        view = make_view(texts)
        windows = plan_l2_windows(view)[0]["windows"]
        self.assertEqual(len(windows), 3)
        for scenario in ("resume", "changed request", "corrupt checkpoint"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as folder:
                cache_path = Path(folder) / "cache.sqlite"
                first = InterruptedJudge()
                with SemanticCache(cache_path) as cache:
                    with self.assertRaisesRegex(NonRetryableLLMError, "fixture interruption"):
                        segment_session(view, first, manifest_sha256="fixture", cache=cache)
                    self.assertEqual(cache.count("l2_window"), 1)
                    self.assertEqual(cache.count("l2"), 0)
                self.assertEqual(first.inputs, [w["prompt"] for w in windows[:2]])

                resumed = view
                if scenario == "changed request":
                    resumed = make_view(["Changed first-turn evidence.", *texts[1:]])
                elif scenario == "corrupt checkpoint":
                    with closing(sqlite3.connect(cache_path)) as db, db:
                        db.execute("UPDATE entries SET payload_json = '{}' WHERE stage_kind = 'l2_window'")

                second = RecordingJudge()
                expected_prompts = [w["prompt"] for w in plan_l2_windows(resumed)[0]["windows"]]
                with SemanticCache(cache_path) as cache:
                    actual = segment_session(resumed, second, manifest_sha256="fixture", cache=cache)
                    self.assertEqual(actual, segment_session(resumed, second, manifest_sha256="fixture", cache=cache))
                self.assertEqual(second.inputs, expected_prompts[1:] if scenario == "resume" else expected_prompts)
                self.assertEqual(actual, segment_session(resumed, RecordingJudge(), manifest_sha256="fixture"))

    def test_single_impossible_turn_preserves_neighbours_and_audits_without_scoring_or_model_escape(self):
        view = make_view(["first decision", "x" * CODEX_INPUT_CHAR_LIMIT, "later decision"])
        be = RecordingJudge()
        with tempfile.TemporaryDirectory() as folder, SemanticCache(Path(folder) / "cache.sqlite") as cache:
            result = evaluate_session_views([view], be, cache=cache)
            repeated = evaluate_session_views([view], be, cache=cache)
        self.assertEqual(len(be.inputs), 2)
        self.assertEqual(result["l2_sessions"], repeated["l2_sessions"])
        eps = result["l2_sessions"][0]["episodes"]
        self.assertEqual([(ep["u_start"], ep["u_end"]) for ep in eps], [(1, 1), (2, 2), (3, 3)])
        skipped = eps[1]
        self.assertEqual(skipped["evidence_status"], "unscorable_input_limit")
        self.assertIsNone(skipped["stage"])
        self.assertFalse(skipped["candidate_checks"])
        audit = skipped["input_limit"]
        self.assertGreater(audit["request_chars"], audit["max_chars"])
        self.assertEqual(audit["human_text_chars"], CODEX_INPUT_CHAR_LIMIT)
        self.assertEqual(len(audit["request_sha256"]), 64)
        report = result["score_report"]
        self.assertEqual(report["execution_status"], "partial")
        self.assertEqual(report["coverage"]["input_limit_turns"], 1)
        self.assertEqual(report["coverage"]["unscorable_evidence_gap_turns"], 0)
        self.assertEqual(report["coverage"]["scorable_turns"], 2)
        self.assertEqual(report["coverage"]["execution"]["gap_ratio"], 1.0)
        self.assertIn("输入超限 1 轮", result["profile_markdown"])

    def test_oversized_optional_context_does_not_break_a_later_real_l3_question(self):
        huge = "p" * (CODEX_INPUT_CHAR_LIMIT + 1)
        view = make_view(["first", huge, "Use the small version for this separate draft."])

        class JudgingNeighbour(RecordingJudge):
            def _call_once(self, *, system_prompt, user_prompt, schema, schema_name):
                if schema_name == "l3_judgement":
                    self.decision_prompt = user_prompt
                    return LLMCallResult(scripted_checks(user_prompt), self.backend_name, self.model_id, 1)
                res = super()._call_once(system_prompt=system_prompt, user_prompt=user_prompt,
                                         schema=schema, schema_name=schema_name)
                if res.data["episodes"][0]["u_start"] == 3:
                    res.data["episodes"][0]["events"] = [{"event_type": "decision_fork", "target": "draft",
                                                         "turn_indices": [3], "evidence_note": "Choice."}]
                return res

        judge = JudgingNeighbour()
        result = evaluate_session_views([view], judge)
        self.assertEqual(result["score_report"]["composite"]["total_valid_checks"], 1)
        self.assertIn("前文第 [2] 轮完整输入超限", judge.decision_prompt)
        self.assertNotIn(huge, judge.decision_prompt)
        self.assertIn(view.turns[-1].user_text, judge.decision_prompt)
        self.assertEqual(result["l2_sessions"][0]["episodes"][1]["input_limit"]["cause"], "human_text_alone_exceeds_limit")

    def test_tool_heavy_gap_is_not_reintroduced_by_an_earlier_l3_context_pointer(self):
        from semantic.candidates import build_candidate_checks
        from semantic.l3_judge import _render_episode_prompt

        view = make_view(["法务核对署名和版权；未通过就退回。", "wait", "按前面已定的条件发布。"])
        heavy = PriorEvidence("event-1", 1, "", "tool-diagnostic" * 85_000)
        view.turns[1].as_of_submission = True
        view.turns[1].prior_evidence = (heavy,)
        view.turns[2].as_of_submission = True
        view.turns[2].prior_evidence = (heavy, PriorEvidence("event-2", 2, "", ""))
        eps = segment_session(view, RecordingJudge())["episodes"]
        self.assertEqual(eps[1]["input_limit"]["cause"], "complete_turn_with_context_exceeds_limit")
        self.assertEqual(eps[1]["input_limit"]["human_text_chars"], 4)
        ep = {**eps[2], "events": [{"event_type":"decision_fork", "target":"draft","turn_indices":[3]}]}
        prompt, visible = _render_episode_prompt(view, ep, build_candidate_checks(view, ep))
        self.assertEqual(visible, {1, 3})
        self.assertIn(view.turns[0].user_text, prompt)
        self.assertIn("INPUT_LIMIT", prompt)
        self.assertIn("完整输入超限", prompt)
        self.assertNotIn("tool-diagnostic", prompt)
        self.assertIn(view.turns[2].user_text, prompt)

    def test_retry_feedback_cannot_overflow_or_shorten_the_turn(self):
        system = "work"
        text = "body" + "u" * (CODEX_INPUT_CHAR_LIMIT - len(codex_request_text(system, "body")) - 500)
        retry = _validation_retry_prompt(system, text, ["long validation " * 500])
        self.assertTrue(retry.startswith(text))
        self.assertIn("Validation failed", retry)
        self.assertLessEqual(len(codex_request_text(system, retry)), CODEX_INPUT_CHAR_LIMIT)

    def test_gui_shares_limits_and_publishes_partial_without_failing_whole_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            snap, out = folder / "snapshot", folder / "gui"
            snap.mkdir()
            texts = ["before", "x" * CODEX_INPUT_CHAR_LIMIT, "after"]
            rows = [{"user_text": t, "event_id": str(i), "timestamp": f"2026-01-01T00:00:0{i}Z"}
                    for i, t in enumerate(texts)]
            (snap / "canonical_sessions.jsonl").write_text(json.dumps(
                {"client": "synthetic", "session_id": "budget", "turns": rows}) + "\n")
            (snap / "raw_telemetry.json").write_text(json.dumps({"M1": {}}))
            exported = export_l2_shards(snap, out, judge_model="mock")
            self.assertEqual(exported["total_work_items"], 2)
            for spec in exported["shards"]:
                packet = json.loads(Path(spec["input_path"]).read_text())
                results = {}
                for item in packet["items"]:
                    idx, = item["expected_turn_indices"]
                    results[item["item_id"]] = {"episodes": [{"u_start": idx, "u_end": idx,
                        "stage": "S1", "goal_summary": "Planning", "is_sim": False, "events": []}]}
                Path(spec["output_path"]).write_text(json.dumps({"binding": packet["binding"], "results": results}))
            import_l2_and_export_l3(snap, out, judge_model="mock")
            final = import_l3_and_score(snap, out, judge_model="mock", install_id_enabled=False)
            self.assertEqual(final["status"], "partial")
            report = json.loads((out / "score_report.json").read_text())
            self.assertEqual(report["coverage"]["input_limit_turns"], 1)
