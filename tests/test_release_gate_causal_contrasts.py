"""Coverage for the decision inputs used to distinguish acknowledgement from release."""
from copy import deepcopy
import unittest

from semantic.canary import build_canary_case_view, load_canary_suite
from semantic.l2_segmenter import _attach_episode_metadata, valid_l2_episodes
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
