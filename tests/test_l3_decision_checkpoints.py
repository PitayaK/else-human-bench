"""Offline coverage for the sliced rubric and per-decision resume contract."""

from pathlib import Path
import tempfile
import unittest

from semantic.cache import SemanticCache
from semantic.candidates import build_candidate_checks
from semantic.context_builder import SessionView, TurnView
from semantic.l3_judge import L3_SYSTEM_PROMPT, judge_episode, slice_l3_rubric
from semantic.llm_client import LLMBackend, LLMCallResult, LLMError
from semantic.schemas import CHECKS
from tests.semantic_fixtures import scripted_checks


def fixture():
    view = SessionView("synthetic", "decisions", [
        TurnView(1, "first", None, "Review print cards.", "complete", "scorable"),
        TurnView(2, "second", None, "Choose the layout with fewer columns.", "complete", "scorable"),
    ])
    episode = {
        "ep_uid": "synthetic:decisions:1", "stage": "S4", "evidence_status": "scorable",
        "u_start": 1, "u_end": 2,
        "events": [
            {"event_type": "revision_feedback", "turn_indices": [1], "target": "print cards"},
            {"event_type": "decision_fork", "turn_indices": [2], "target": "layout"},
        ],
    }
    return view, episode


class RecordingBackend(LLMBackend):
    backend_name = "synthetic"
    model_id = "synthetic:packets"

    def __init__(self):
        self.calls = []
        self.fail_at = None

    def _call_once(self, *, system_prompt, user_prompt, schema, schema_name):
        payload = scripted_checks(user_prompt)
        cutoff = max(turn for row in payload["checks"] for turn in row["evidence_turns"])
        fields = schema["properties"]["checks"]["items"]["properties"]
        self.calls.append((cutoff, system_prompt, set(fields)))
        if cutoff == self.fail_at:
            raise LLMError("Paused before judgement finished")
        return LLMCallResult({"checks": [{key: row[key] for key in fields} for row in payload["checks"]]},
                             self.backend_name, self.model_id, 5)


class L3DecisionCheckpoints(unittest.TestCase):
    def test_slice_from_both_sources_preserves_the_original_blocks_and_shared_rules(self):
        worker = Path(__file__).resolve().parents[1] / "skills/else-human-bench/references/l3_worker_prompt.md"
        for template in (L3_SYSTEM_PROMPT, worker.read_text(encoding="utf-8")):
            with self.subTest(template=template[:40]):
                prefix, rest = template.split("- **D1-C1（", 1)
                d1c1, _ = rest.split("- **D1-C2（", 1)
                _, rest = template.split("- **D3-C1（", 1)
                d3c1, _ = rest.split("- **D3-C2（", 1)
                _, suffix = template.split("输出必须是严格 JSON。", 1)
                self.assertEqual(slice_l3_rubric(template, CHECKS), template)
                self.assertEqual(slice_l3_rubric(template, ["D3-C1", "D1-C1"]),
                                 prefix + "- **D1-C1（" + d1c1 + "- **D3-C1（" + d3c1
                                 + "输出必须是严格 JSON。" + suffix)
        with self.assertRaises(ValueError):
            slice_l3_rubric(L3_SYSTEM_PROMPT, ["D6-C1"])
        with self.assertRaises(ValueError):
            slice_l3_rubric(L3_SYSTEM_PROMPT.replace("- **D3-C2（", "- **D3-C1（"), ["D1-C1"])
        with self.assertRaises(ValueError):
            slice_l3_rubric(L3_SYSTEM_PROMPT.replace("- **D1-C2（", "共享规则\n- **D1-C2（"), ["D1-C2"])

    def test_resume_reuses_only_complete_decisions_and_keeps_canonical_results(self):
        view, episode = fixture()
        backend = RecordingBackend()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "semantic.sqlite"
            backend.fail_at = 2
            with SemanticCache(path) as cache:
                with self.assertRaises(LLMError):
                    judge_episode(view, episode, backend, cache=cache, max_retries=1)
                self.assertEqual(cache.count("l3_decision"), 1)
                self.assertEqual(cache.count("l3"), 0)
            self.assertEqual([call[0] for call in backend.calls], [1, 2])

            backend.fail_at = None
            backend.calls.clear()
            with SemanticCache(path) as cache:
                result = judge_episode(view, episode, backend, cache=cache)
                self.assertEqual([call[0] for call in backend.calls], [2])
                self.assertEqual(result["llm_calls"], 1)
                self.assertEqual(cache.count("l3_decision"), 2)
                self.assertEqual(cache.count("l3"), 1)
                self.assertEqual(judge_episode(view, episode, backend, cache=cache)["llm_calls"], 0)

                view.turns[1].user_text = "Choose the simpler visual grid."
                self.assertEqual(judge_episode(view, episode, backend, cache=cache)["llm_calls"], 1)
                self.assertEqual([call[0] for call in backend.calls], [2, 2])
                self.assertEqual(cache.count("l3_decision"), 3)

            expected = {row["candidate_id"]: (row["check_id"], row["event_type"], row["target"])
                        for row in build_candidate_checks(view, episode)}
            self.assertEqual({row["candidate_id"]: (row["check_id"], row["event_type"], row["target"])
                              for row in result["checks"]}, expected)
            self.assertIn("- **D4-C1（", backend.calls[0][1])
            self.assertNotIn("- **D3-C2（", backend.calls[0][1])
            self.assertNotIn("须原样返回其 candidate_id、check_id、event_type 与 target", backend.calls[0][1])
            self.assertIn("每条判定必须提供准确的 evidence_turns", backend.calls[0][1])
            self.assertEqual(backend.calls[0][2],
                             {"candidate_id", "verdict", "actor_attribution", "evidence_turns", "reason"})

    def test_single_decision_uses_the_episode_cache_without_a_second_write(self):
        view, episode = fixture()
        episode["events"].pop()
        backend = RecordingBackend()
        with tempfile.TemporaryDirectory() as tmp, SemanticCache(Path(tmp) / "semantic.sqlite") as cache:
            self.assertEqual(judge_episode(view, episode, backend, cache=cache)["llm_calls"], 1)
            self.assertEqual(judge_episode(view, episode, backend, cache=cache)["llm_calls"], 0)
            self.assertEqual(cache.count("l3_decision"), 0)
            self.assertEqual(cache.count("l3"), 1)

    def test_custom_prompt_keeps_full_wire_contract(self):
        view, episode = fixture()
        backend = RecordingBackend()
        judge_episode(view, episode, backend, system_prompt="Custom judge protocol.")
        self.assertTrue(all(prompt == "Custom judge protocol." for _, prompt, _ in backend.calls))
        self.assertTrue(all({"check_id", "event_type", "target"} <= fields for _, _, fields in backend.calls))


if __name__ == "__main__":
    unittest.main()
