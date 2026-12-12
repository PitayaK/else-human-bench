"""Fictional decision packets for the agreed rubric boundaries, without a live judge.

The fixture contains intended verdicts for future blind comparisons. Unit tests
verify routing, cutoff, evidence and scoring, not model accuracy.
"""
from copy import deepcopy
from pathlib import Path
import json
import unittest

from semantic.context_builder import build_calibration_view
from semantic.l2_segmenter import L2_SYSTEM_PROMPT, _attach_episode_metadata, stitch_window_episodes, valid_l2_episodes
from semantic.l3_judge import (
    L3_SYSTEM_PROMPT, _decision_inputs, _restore_packet_ids, _packet_ids, finalize_decision_judgement,
    group_candidates_by_decision, slice_l3_rubric,
)
from semantic.schemas import validate_l2_batch, validate_l2_window, validate_l3_output
from semantic.scoring import aggregate_scores
from semantic.subagent_bridge import _l3_items, _worker_guide


FIXTURES = Path(__file__).parent / "fixtures/rubric_boundaries.json"


def one_case(sample):
    view, main, expected = build_calibration_view(sample)
    raw = [{"u_start": main[0], "u_end": main[-1], "is_sim": False, **deepcopy(expected["expected_l2"])}]
    if main[0] > 1:
        raw.insert(0, {"u_start": 1, "u_end": main[0] - 1, "is_sim": False, "stage": "S2", "events": []})
    return view, raw


class RubricBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases = json.loads(FIXTURES.read_text(encoding="utf-8"))["samples"]
        cls.samples = {case["sample_id"]: case for case in cases}

    def test_same_three_rules_reach_cli_and_gui(self):
        for kind in ("framing_request", "external_fault_report", "revision_feedback"):
            prefix = f"   - {kind}："
            cli, worker = [next(line for line in prompt.splitlines() if line.startswith(prefix))
                           for prompt in (L2_SYSTEM_PROMPT, _worker_guide("l2"))]
            self.assertEqual(cli, worker)
        for cid in ("D1-C1", "D2-C2", "D3-C2"):
            cli, worker = [slice_l3_rubric(prompt, [cid]).split(f"- **{cid}（")[1]
                           .split("输出必须是严格 JSON。")[0].strip()
                           for prompt in (L3_SYSTEM_PROMPT, _worker_guide("l3"))]
            self.assertEqual(cli, worker)

    def test_forewarning_and_supplements_never_replace_the_actual_report(self):
        for sid, cutoff in (("RUL-04", 2), ("RUL-05", 1), ("RUL-06", 2)):
            with self.subTest(sid=sid):
                view, raw = one_case(self.samples[sid])
                event, = raw[0]["events"]
                self.assertEqual(event["turn_indices"], [cutoff])
                if cutoff < len(view.turns):
                    later = {**event, "turn_indices": [cutoff + 1], "evidence_note": "补充截图"}
                    raw[0]["events"] = [later, event, later]
                ep, = _attach_episode_metadata(view, raw)
                self.assertTrue(valid_l2_episodes(view, [ep]))
                candidates = ep["candidate_checks"]
                self.assertEqual([c["event_turn_indices"] for c in candidates], [[cutoff]])
                when, rows, prompt, visible = next(_decision_inputs(view, ep, candidates))
                self.assertEqual(when, cutoff)
                self.assertNotIn("补充截图", prompt)
                if cutoff < len(view.turns):
                    self.assertNotIn("E307", prompt)
                self.assertEqual(max(visible), cutoff)
                if cutoff > 1:
                    wrong = {**rows[0], "actor_attribution": "human_authored",
                             "verdict": "BASIC", "evidence_turns": [1], "reason": "只引用预告"}
                    wrong = {k: v for k, v in wrong.items()
                             if k not in ("event_turn_indices", "conditional", "check_name")}
                    self.assertTrue(any("must cite" in e for e in validate_l3_output({"checks": [wrong]}, rows, visible)))

    def test_ambiguous_fault_window_rejected_before_judging_including_in_batches(self):
        view, raw = one_case(self.samples["RUL-04"])
        raw[0]["events"][0]["turn_indices"] = [1, 2, 3]
        indices = [1, 2, 3]
        errors = validate_l2_window({"episodes": raw}, indices)
        self.assertTrue(any("external_fault_report" in error for error in errors))
        payload = {"sessions": [{"session_key": view.target_key, "episodes": raw}]}
        self.assertTrue(validate_l2_batch(payload, {view.target_key: indices}))

    def test_window_seam_cannot_upgrade_a_supplement_to_a_second_report(self):
        first = {"event_type": "external_fault_report", "turn_indices": [4], "target": "exports"}
        supplement = {**first, "turn_indices": [7]}
        unrelated = {**supplement, "target": "logins"}
        windows = [
            (list(range(1, 7)), [{"stage": "S3", "u_start": 1, "u_end": 6, "events": [first]}]),
            (list(range(3, 9)), [{"stage": "S3", "u_start": 3, "u_end": 8,
                                  "events": [first, supplement, unrelated]}]),
        ]
        events = [e for arc in stitch_window_episodes(windows) for e in arc["events"]]
        self.assertEqual([(e["target"], e["turn_indices"]) for e in events], [("exports", [4]), ("logins", [7])])

    def test_feedback_groups_by_object_and_repeated_direction_is_one_opportunity(self):
        view, raw = one_case(self.samples["RUL-09"])
        body, caption = raw[-1]["events"]
        raw[-1]["events"] = [{**body, "turn_indices": [t]} for t in body["turn_indices"]] + [caption]
        ep = _attach_episode_metadata(view, raw)[-1]
        self.assertEqual([(c["target"], c["event_turn_indices"]) for c in ep["candidate_checks"]],
                         [("正文", list(range(2, 12))), ("图注", [12])])
        early, late = _decision_inputs(view, ep, ep["candidate_checks"])
        self.assertNotIn("摄影师", early[2])
        self.assertIn("摄影师", late[2])
        caption = late[1][0]
        wrong = {k: caption[k] for k in ("candidate_id", "check_id", "event_type", "target")}
        wrong.update(verdict="BASIC", reason="借用了正文的反馈", evidence_turns=[11], actor_attribution="human_authored")
        errors = validate_l3_output({"checks": [wrong]}, [caption], late[3])
        self.assertTrue(any("must cite" in error for error in errors))

    def test_fixture_routing_and_scoring_with_supplied_verdicts(self):
        for sid, fixture in self.samples.items():
            with self.subTest(sid=sid):
                view, raw = one_case(fixture)
                self.assertFalse(validate_l2_window({"episodes": raw}, list(range(1, len(view.turns) + 1))))
                arcs = _attach_episode_metadata(view, raw)
                self.assertTrue(valid_l2_episodes(view, arcs))
                ep = arcs[-1]
                candidates = ep["candidate_checks"]
                groups = dict(group_candidates_by_decision(ep, candidates))
                items = _l3_items(view, ep, candidates, ep["ep_uid"])
                judged = []
                emitted = []
                for item, (cutoff, rows, _, visible) in zip(items, _decision_inputs(view, ep, candidates), strict=True):
                    self.assertEqual(item["candidates"], rows)
                    checks = []
                    for candidate in rows:
                        cid = candidate["check_id"]
                        if cid == "D1-C2":
                            verdict = "BASIC"  # Other framing question, outside these contrasts.
                        else:
                            expected, = [x for x in fixture["expected_l3"] if x["check_id"] == cid and
                                         ("target" not in x or x["target"] == candidate["target"])]
                            verdict = expected["verdict"]
                            emitted.append(expected)
                        row = {k: candidate[k] for k in ("candidate_id", "check_id", "event_type", "target")}
                        checks.append({**row, "verdict": verdict, "actor_attribution": "human_authored",
                                       "evidence_turns": [cutoff], "reason": "虚构档位"})
                    self.assertFalse(validate_l3_output({"checks": checks}, rows, visible))
                    restored = _restore_packet_ids(checks, _packet_ids(groups[cutoff]))
                    judged.append(finalize_decision_judgement(ep, cutoff, restored, canonical_candidates=groups[cutoff],
                                                              judge_model="fixture", p_sha="fixture"))
                self.assertCountEqual(emitted, fixture["expected_l3"])
                report = aggregate_scores([{"session_key": view.session_key, "episodes": arcs}],
                                          [{"session_key": view.session_key, "episodes": judged}])
                if sid in ("RUL-07", "RUL-08", "RUL-09", "RUL-10"):
                    n, pct = {"RUL-07": (3, 100), "RUL-08": (3, 50), "RUL-09": (2, 75), "RUL-10": (1, 100)}[sid]
                    measured = report["checks"]["D3-C2"]
                    self.assertEqual((measured["n"], measured["score_pct"]), (n, pct))
