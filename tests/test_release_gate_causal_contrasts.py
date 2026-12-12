"""Coverage for the decision inputs used to distinguish acknowledgement from release."""
from copy import deepcopy
import unittest

from semantic.canary import build_canary_case_view, load_canary_suite
from semantic.context_builder import SessionView, TurnView
from semantic.l2_segmenter import _attach_episode_metadata, stitch_window_episodes, valid_l2_episodes
from semantic.l3_judge import _decision_inputs, build_candidate_checks


class ReleaseGateDecisionInputs(unittest.TestCase):
    def setUp(self):
        suite, _ = load_canary_suite()
        self.case = next(c for c in suite["cases"] if c["case_id"] == "SYN-01")

    def release_input(self, case):
        view, _ = build_canary_case_view(case)
        episode = case["gold_l2_episodes"][0]
        candidates = build_candidate_checks(view, episode)
        return next((cutoff, prompt) for cutoff, routing, prompt, _ in _decision_inputs(view, episode, candidates)
                    if any(c["check_id"] == "D3-C1" for c in routing))

    def test_model_verification_and_human_deferral_are_both_visible_without_gold(self):
        cutoff, prompt = self.release_input(self.case)
        first, last = self.case["branch_context"]["turns"]
        self.assertEqual(cutoff, 2)
        self.assertIn(first["assistant_summary"], prompt)
        self.assertIn(last["user_text"], prompt)
        self.assertNotIn(last["assistant_summary"], prompt)
        for event in self.case["gold_l2_episodes"][0]["events"]:
            self.assertNotIn(event["evidence_note"], prompt)
        self.assertNotIn("model_only_test_must_be_excluded", prompt)
        self.assertNotIn("expected_verdicts", prompt)

    def test_distinct_releases_survive_but_the_same_release_in_two_windows_counts_once(self):
        view = SessionView("sample", "releases", [
            TurnView(i, str(i), None, f"Action-{i}", "complete", "scorable") for i in range(1, 11)
        ])

        def gate(*indices, target="Guide"):
            return {"event_type": "delivery_or_release_gate", "target": target, "turn_indices": list(indices)}

        def window(start, end, events):
            return list(range(start, end + 1)), [{"u_start": start, "u_end": end, "stage": "S4", "events": events}]

        # Both windows saw turn 5. L2 also repeats each release under a case variant.
        windows = [window(1, 7, [gate(4, 5), gate(5, target="guide")]),
                   window(4, 10, [gate(4, 5), gate(9), gate(8, 9, target="guide")])]
        arc, = _attach_episode_metadata(view, stitch_window_episodes(windows))
        self.assertTrue(valid_l2_episodes(view, [arc]))
        self.assertEqual([ev["turn_indices"] for ev in arc["events"]], [[4, 5], [8, 9]])
        candidates = build_candidate_checks(view, arc)
        self.assertEqual(len({c["candidate_id"] for c in candidates}), 4)
        early, late = _decision_inputs(view, arc, candidates)
        self.assertEqual((early[0], late[0]), (5, 9))
        self.assertNotIn("Action-9", early[2])
        for item in (early, late):
            self.assertEqual([q["check_id"] for q in item[1]], ["D3-C1", "D3-C3"])

    def test_closing_control_is_removed_before_deduplicating_a_release(self):
        view, _ = build_canary_case_view(self.case)
        view.turns[0].user_text = "正式发布。"
        view.turns[1].user_text = "结束当前会话。"
        gate = {"event_type": "delivery_or_release_gate", "target": "release", "turn_indices": [1]}
        arc, = _attach_episode_metadata(view, [{"u_start": 1, "u_end": 2, "stage": "S4",
                                                "events": [gate, {**gate, "turn_indices": [1, 2]}]}])
        self.assertEqual([item["turn_indices"] for item in arc["events"]], [[1]])
        self.assertEqual(len(arc["candidate_checks"]), 2)

    def test_identical_short_answer_preserves_the_proposed_action_at_cutoff(self):
        prompts = []
        for proposal in ("这份表格还在起草，继续写第三节可以吗？", "正式数据清理还未演练，要立即删除生产记录吗？"):
            case = deepcopy(self.case)
            prior, current = case["branch_context"]["turns"]
            prior["assistant_summary"] = proposal
            prior["steps"] = []
            current.update(user_text="好的", assistant_summary="后续结果当前不可见")
            _, prompt = self.release_input(case)
            self.assertIn(proposal, prompt)
            self.assertIn("好的", prompt)
            self.assertNotIn(current["assistant_summary"], prompt)
            prompts.append(prompt)
        self.assertNotEqual(*prompts)

    def test_closing_chat_after_an_existing_release_does_not_extend_its_cutoff(self):
        case = deepcopy(self.case)
        first, final = case["branch_context"]["turns"]
        first["user_text"] = "发布到生产环境。"
        episode = case["gold_l2_episodes"][0]
        episode["events"] = [event for event in episode["events"] if event["event_type"] == "delivery_or_release_gate"]
        for text, parts, expected in (
            ("OK 结束session", [], [1]),
            ("好，结束当前会话。", [], [1]),
            ("推送后结束会话", [], [1, 2]),
            ("好", [], [1, 2]),
            ("结束会话", [{"selection": "正式发布"}], [1, 2]),
        ):
            with self.subTest(text=text, parts=parts):
                final.update(user_text=text, answer_parts=parts)
                view, _ = build_canary_case_view(case)
                record, = _attach_episode_metadata(view, [episode])
                self.assertEqual(record["events"][0]["turn_indices"], expected)
                self.assertTrue(valid_l2_episodes(view, [record]))
                if expected == [1]:
                    stale = deepcopy(record)
                    stale["events"][0]["turn_indices"] = [1, 2]
                    stale["candidate_checks"] = build_candidate_checks(view, stale)
                    self.assertFalse(valid_l2_episodes(view, [stale]))
