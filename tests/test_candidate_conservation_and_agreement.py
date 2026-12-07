"""Regression tests for decision-time judging, candidate conservation and event matching."""
from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from scripts.validate_semantic import _match_events
from semantic.cache import SemanticCache
from semantic.candidates import build_candidate_checks
from semantic.context_builder import SessionView, TurnView
from semantic.l2_segmenter import _attach_episode_metadata
from semantic.l3_judge import _decision_inputs, _episode_cache_key, _render_episode_prompt, judge_episode, prompt_sha256
from semantic import L3_RUBRIC_VERSION
from semantic.llm_client import LLMBackend, LLMCallResult
from semantic.schemas import validate_finalized_checks, validate_l3_output
from tests.semantic_fixtures import scripted_checks


def event(turn, target, kind="decision_fork"):
    return {"turn_indices": [turn], "target": target, "event_type": kind, "evidence_note": "A choice"}


def fixture(events, n=2):
    turns = [TurnView(i, f"turn-{i}", None, f"Choice {i}", "complete", "scorable") for i in range(1, n + 1)]
    view = SessionView("local_export", "example", turns)
    episode = _attach_episode_metadata(view, [{"stage": "S4", "u_start": 1, "u_end": n,
                                              "events": events, "evidence_status": "scorable"}])[0]
    return view, episode


def answer(candidate, verdict="STRONG"):
    row = {k: candidate[k] for k in ("candidate_id", "check_id", "target", "event_type")}
    return {**row, "verdict": verdict, "reason": "Synthetic reason", "actor_attribution": "human_authored",
            "evidence_turns": candidate["event_turn_indices"]}


class CandidateContract(unittest.TestCase):
    def test_unique_id_persisted_in_l2_and_reconstructible(self):
        view, ep = fixture([event(1, "paper"), event(1, "fabric"), event(2, "release", "delivery_or_release_gate")])
        initial = ep["candidate_checks"]
        old_l2 = {k: v for k, v in ep.items() if k != "candidate_checks"}
        rebuilt = build_candidate_checks(view, json.loads(json.dumps(old_l2)))
        self.assertEqual(initial, rebuilt)
        self.assertEqual(len({c["candidate_id"] for c in initial}), 4)
        changed_turn = deepcopy(old_l2)
        changed_turn["events"][0]["turn_indices"] = [2]
        self.assertNotEqual(initial[0]["candidate_id"], build_candidate_checks(view, changed_turn)[0]["candidate_id"])

    def test_expansion_renaming_missing_and_cross_bucket_rejected(self):
        view, ep = fixture([event(1, "poster"), event(2, "release", "delivery_or_release_gate")])
        d4, d3, conditional = build_candidate_checks(view, ep)
        d4_row = answer(d4)
        one = {"checks": [d4_row]}
        self.assertEqual(validate_l3_output(one, [d4], {1}), [])
        for bad in (
            [{**d4_row, "candidate_id": f"unrequested-{i}", "target": f"item-{i}"} for i in range(50)],
            [d4_row] * 50,
            [{**d4_row, "target": "Poster"}],
            [{**d4_row, "unexpected": "extra"}],
            [{**d4_row, "candidate_id": "other-arc"}],
            [{k: v for k, v in d4_row.items() if k != "candidate_id"}],
            [{**d4_row, "evidence_turns": [2]}],
        ):
            self.assertTrue(validate_l3_output({"checks": bad}, [d4], {1, 2}))
        candidates = [d4, d3, conditional]
        self.assertTrue(validate_l3_output({"checks": [d4_row, answer(d3)]}, candidates, {1, 2}))
        final = {"checks": [d4_row, answer(d3)], "not_triggered": [answer(conditional, "NO_OPPORTUNITY")],
                 "excluded_model_only": []}
        self.assertFalse(validate_finalized_checks(final, candidates, {1, 2}))
        final["excluded_model_only"].append({**d4_row, "verdict": "EXCLUDED_MODEL_ONLY", "actor_attribution": "model_only_uncredited"})
        self.assertTrue(validate_finalized_checks(final, candidates, {1, 2}))

    def test_identical_decisions_have_identical_prompts_under_different_tool_outcomes(self):
        pairs = json.loads((Path(__file__).parent / "fixtures" / "decision_outcome_pairs.json").read_text())
        for case in pairs:
            before = case["prior_turns"]
            i = len(before) + 1
            episode = {"ep_uid": "synthetic:label:1", "stage": case["stage"], "evidence_status": "scorable",
                       "u_start": 1, "u_end": i, "events": case["events"]}
            rendered = []
            for reply in case["post_action_assistant"].values():
                turns = [TurnView(j, f"e{j}", None, t["human"], "complete", "scorable", assistant_text=t["assistant"])
                         for j, t in enumerate(before, 1)]
                turns.append(TurnView(i, f"e{i}", None, case["human"], "complete", "scorable", assistant_text=reply))
                view = SessionView("synthetic", "label", turns)
                candidates = build_candidate_checks(view, episode)
                self.assertTrue(set(case["primary_expected"]).issubset(c["check_id"] for c in candidates))
                prompt, _ = _render_episode_prompt(view, episode, candidates)
                self.assertIn(case["human"], prompt)
                self.assertNotIn(reply, prompt)
                rendered.append(prompt)
            self.assertEqual(rendered[0], rendered[1])

    def test_retrospective_target_is_hidden_and_wrong_raw_label_is_retried(self):
        from semantic.subagent_bridge import _l3_items
        hidden = "OUTCOME: the second calibration passed"
        view, ep = fixture([event(1, "Choice 1"), event(1, hidden)])
        view.turns[1].user_text = hidden
        ep["events"][1]["evidence_note"] = "LATER_NOTE: next review passed"
        canonical = build_candidate_checks(view, ep)
        visible_label, hidden_label = canonical
        cutoff, worker_candidates, prompt, visible = next(_decision_inputs(view, ep, canonical))
        self.assertEqual((cutoff, visible), (1, {1}))
        self.assertEqual(worker_candidates[0]["target"], visible_label["target"])
        self.assertTrue(worker_candidates[1]["target"].startswith("object-"))
        self.assertEqual([c["candidate_id"] for c in worker_candidates], ["C1", "C2"])
        self.assertNotIn(hidden_label["candidate_id"], prompt)
        self.assertNotIn(hidden, prompt)
        self.assertNotIn("LATER_NOTE", prompt)
        item, = _l3_items(view, ep, canonical, ep["ep_uid"])
        self.assertEqual(item["candidates"], worker_candidates)
        self.assertNotIn(hidden_label["candidate_id"], json.dumps(item))
        self.assertNotIn(hidden, json.dumps(item))
        self.assertNotIn("LATER_NOTE", json.dumps(item))

        class Backend(LLMBackend):
            backend_name = "synthetic"
            model_id = "local:example"
            calls = 0

            def _call_once(self, *, system_prompt, user_prompt, schema, schema_name):
                self.calls += 1
                response = scripted_checks(user_prompt)
                if self.calls == 1:
                    response["checks"][1]["target"] = hidden
                return LLMCallResult(response, self.backend_name, self.model_id, 1)

        backend = Backend()
        with tempfile.TemporaryDirectory() as tmp, SemanticCache(Path(tmp) / "cache") as cache:
            record = judge_episode(view, ep, backend, cache=cache, max_retries=2)
            self.assertEqual(backend.calls, 2)
            self.assertEqual(record["checks"][1]["target"], hidden)
            self.assertEqual(record["checks"][1]["candidate_id"], hidden_label["candidate_id"])
            cached = judge_episode(view, ep, backend, cache=cache)
            self.assertEqual((backend.calls, cached["checks"]), (2, record["checks"]))

    def test_cli_short_ids_reset_per_cutoff_and_reordered_responses_restore_durable_ids(self):
        view, ep = fixture([event(1, "blue"), event(1, "yellow"), event(2, "second")])
        canonical = build_candidate_checks(view, ep)
        ids = {c["target"]: c["candidate_id"] for c in canonical}
        seen = []
        class Backend(LLMBackend):
            backend_name = "synthetic"
            model_id = "synthetic:local"
            def _call_once(self, *, system_prompt, user_prompt, schema, schema_name):
                aliases = schema["properties"]["checks"]["items"]["properties"]["candidate_id"]["enum"]
                seen.append(aliases)
                assert all(uid not in user_prompt for uid in ids.values())
                response = scripted_checks(user_prompt)
                response["checks"].reverse()
                if len(seen) == 1:
                    response["checks"][0]["candidate_id"] = "C9"
                return LLMCallResult(response, self.backend_name, self.model_id, 1)
        result = judge_episode(view, ep, Backend(), max_retries=2)
        self.assertEqual(seen, [["C1", "C2"], ["C1", "C2"], ["C1"]])
        self.assertEqual({r["target"]:r["candidate_id"] for r in result["checks"]}, ids)
        self.assertEqual(len(set(ids.values())), 3)

    def test_invalid_response_retried_and_corrupt_cache_ignored(self):
        view, ep = fixture([event(1, "release", "delivery_or_release_gate")])

        class Backend(LLMBackend):
            backend_name = "synthetic"
            model_id = "synthetic:local"
            calls = 0

            def _call_once(self, *, system_prompt, user_prompt, schema, schema_name):
                self.calls += 1
                response = scripted_checks(user_prompt)
                if self.calls == 1:
                    response["checks"].pop()
                return LLMCallResult(response, self.backend_name, self.model_id, 1)

        backend = Backend()
        candidates = build_candidate_checks(view, ep)
        with tempfile.TemporaryDirectory() as tmp, SemanticCache(Path(tmp) / "cache") as cache:
            cache.put(stage_kind="l3", manifest_sha256="test", spec_version=L3_RUBRIC_VERSION,
                      judge_model=backend.model_id, prompt_sha256=prompt_sha256(),
                      target_key=_episode_cache_key(ep["ep_uid"], list(_decision_inputs(view, ep, candidates))), payload={"ep_uid": ep["ep_uid"], "checks": []}, meta={})
            result = judge_episode(view, ep, backend, manifest_sha256="test", cache=cache, max_retries=2)
            self.assertEqual(backend.calls, 2)
            self.assertEqual(result["llm_calls"], 2)
            self.assertEqual(validate_finalized_checks(result, candidates, {1, 2}), [])
            self.assertEqual(judge_episode(view, ep, backend, manifest_sha256="test", cache=cache)["llm_calls"], 0)
            self.assertEqual(backend.calls, 2)


class ObjectTurnEventMatching(unittest.TestCase):
    def test_one_decision_vs_nine_unrelated(self):
        reference = [event(1, "card-1")]
        predicted = [event(t, f"card-{t}") for t in range(2, 11)]
        self.assertEqual(_match_events(reference, predicted),
                         {"matched": 0, "missed": 1, "false_positive": 9, "duplicate_predictions": 0})

    def test_duplicates_tolerance_and_maximum_one_to_one(self):
        reference = [event(2, "card"), event(4, "Card")]
        predicted = [event(3, "card"), event(2, "card"), event(2, "card"),
                     event(12, "card"), event(2, "card", "revision_feedback")]
        expected = {"matched": 2, "missed": 0, "false_positive": 3, "duplicate_predictions": 1}
        self.assertEqual(_match_events(reference, predicted), expected)
        self.assertEqual(_match_events(reference[::-1], predicted[::-1]), expected)
        self.assertEqual(_match_events([], [event(7, "card"), event(7, "card")]),
                         {"matched": 0, "missed": 0, "false_positive": 2, "duplicate_predictions": 1})
