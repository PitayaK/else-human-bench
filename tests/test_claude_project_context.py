"""The project relationship and the human's visible instruction are independent observations."""
import json
import unittest
from pathlib import Path

from parsers import claude_chat
from pipeline.source_records import mirrors
from semantic.candidates import build_candidate_checks
from semantic.context_builder import build_session_view
from semantic.l3_judge import _render_episode_prompt
from semantic.l2_segmenter import _attach_episode_metadata, _render_window_prompt, valid_l2_episodes
from semantic.scoring import aggregate_scores, render_profile_markdown
from semantic.submission import build_anonymous_submission


PROJECT = "12345678-1234-4123-8123-123456789001"
ANOTHER = "12345678-1234-4123-8123-123456789002"


def sample(text, *, attached=False, project=True):
    msg = {"uuid": "fixture-user", "sender": "human", "created_at": "2026-07-01T09:00:00Z",
           "text": text, "parent_message_uuid": claude_chat.ROOT_UUID,
           "attachments": [{"file_name": "sample.txt"}] if attached else []}
    raw = {"uuid": "fixture-session", "chat_messages": [msg]}
    if project:
        raw["project_uuid"] = PROJECT
    session, = claude_chat.export_sessions([raw], Path("fixture.json"), {})
    return session


def view_of(session):
    return build_session_view([session], session)


def events(view, *, decisions=(1,), note="程序不能将这个模型自由生成的判断当作真人委托"):
    episode = {"u_start": 1, "u_end": len(view.turns), "stage": "S2", "evidence_status": "scorable",
               "is_sim": False, "goal_summary": "fixture", "events": [
                   {"event_type": name, "turn_indices": list(decisions), "target": "fixture", "evidence_note": note}
                   for name in ("framing_request", "constrained_change")]}
    return _attach_episode_metadata(view, [episode])[0]


def check_ids(ep):
    return [c["check_id"] for c in ep["candidate_checks"]]


class ProjectCoverage(unittest.TestCase):
    def test_associations_and_settings_are_metadata_only(self):
        context = claude_chat._project_context
        self.assertEqual(context([{}, {"project_uuid": PROJECT}])["membership"], "confirmed")
        self.assertEqual(context([{"project": {"uuid": PROJECT}}])["membership"], "confirmed")
        self.assertEqual(context([{"project_uuid": PROJECT}, {"project_uuid": ANOTHER}])["membership"], "conflicting")
        self.assertEqual(context([{"project_uuid": PROJECT}, {"project_uuid": None}])["membership"], "conflicting")
        self.assertEqual(context([{"project_uuid": "not-an-id"}])["membership"], "conflicting")
        self.assertEqual(context([{"project_uuid": None}])["membership"], "none")
        self.assertEqual(context([{"chat_messages": [{"text": PROJECT, "project_uuid": PROJECT}]}])["membership"], "unknown")
        tagged = context([{"project_uuid": PROJECT, "project_instructions": "PRIVATE RULE"}])
        self.assertEqual(tagged["instructions"], "present_without_decision_time")
        self.assertNotIn(PROJECT, json.dumps(tagged))
        self.assertNotIn("PRIVATE RULE", json.dumps(tagged))

    def test_browser_and_native_export_mirrors_merge_observed_binding_privately(self):
        for other_project, expected in ((None, "confirmed"), (PROJECT, "confirmed"), (ANOTHER, "conflicting")):
            a = sample("请按原计划制作校样")
            b = sample("请按原计划制作校样", project=False)
            if other_project:
                b["claude_project_context"], b["_claude_project_binding"] = claude_chat._project_observation(
                    [{"project_uuid": other_project}])
            out, _ = mirrors([b, a])
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["claude_project_context"]["membership"], expected)
            self.assertNotIn("_claude_project_binding", out[0])
            self.assertNotIn(PROJECT, json.dumps(out))

    def test_structural_material_guards_even_when_l2_invents_framing(self):
        view = view_of(sample("", attached=True))
        self.assertEqual(view.project_openings, {1})
        self.assertIn("CLAUDE_PROJECT_OPENINGS", _render_window_prompt(view, view.turns))
        ep = events(view)
        self.assertEqual(check_ids(ep), ["D1-C2"])
        self.assertEqual(ep["project_blind_excluded_candidates"], {"D1-C1": 1, "D1-C3": 1})
        self.assertTrue(valid_l2_episodes(view, [ep]))
        self.assertNotIn("D1-C1", [c["check_id"] for c in build_candidate_checks(view, ep)])
        report = aggregate_scores([{"session_key": view.session_key, "episodes": [ep]}], [])
        self.assertEqual(report["composite"]["total_valid_checks"], 0)
        self.assertIn("Claude 开场语境", render_profile_markdown(report))
        submission = build_anonymous_submission(report, [], [])
        cov = submission["capability_profile"]["coverage"]
        self.assertEqual(cov["project_blind_excluded_candidates"], {"D1-C1": 1, "D1-C3": 1})

    def test_same_words_only_in_source_versus_outer_user_task(self):
        request = "请把这份材料排为双页校样"
        for text in (f"<article>{request}</article>", f"~~~text\n{request}\n~~~",
                     f"> {request}", f"以下是原文。\n<article>{request}</article>", f"原文：\n我的任务：{request}", f"标题：{request}", "2024 年 3 月 6 日，纪录片摄制组来到成都。",
                     "原文：采访手记\n我的任务：采访导演。",
                     f"这是篇采访正文。\n\n“{request}。”他说。", "只是一个标题", f"这是原稿的一句话。“{request}。”作者这样写。"):
            with self.subTest(source=text):
                ep = events(view_of(sample(text)), note=request)
                self.assertEqual(check_ids(ep), ["D1-C2"])
                self.assertEqual(check_ids(events(view_of(sample(text, attached=True)))), ["D1-C2"])
        for text in (request, "润色附件里的采访稿，保留所有引语。", "请润色附件里的采访稿。",
                     "原文：这是一段正文。\n\n我的任务：润色并保留引语。",
                     "## 任务：润色附件里的采访稿，并保留全部直接引语。", "这是一段背景。你帮我看看材料。", "背景内容。\n你帮我写一版。", "把服务器的旧数据清空。", f"{request}\n<article>正文。</article>",
                     f"<document>{request}</document>\n我的任务：{request}",
                     f"背景如下。\n<article>源材料</article>\n{request}"):
            with self.subTest(request=text):
                ep = events(view_of(sample(text)), note="无逐字引用")
                self.assertEqual(check_ids(ep), ["D1-C1", "D1-C2", "D1-C3"])

    def test_eligible_visible_goal_keeps_the_project_source_contract_at_its_decision(self):
        view = view_of(sample("请按这份材料做一份展示图", attached=True))
        ep = events(view)
        prompt, _ = _render_episode_prompt(view, ep, ep["candidate_checks"])
        self.assertIn("来源边界：当前 Claude Project 的历史指令未导出", prompt)
        self.assertNotIn("程序不能将这个模型自由生成的判断", prompt)

    def test_later_human_choice_and_other_clients_stay_eligible(self):
        session = sample("", attached=True)
        session["turns"].append({**session["turns"][0], "user_text": "直接发布。",
                                 "user_message_id": "fixture-two", "parent_status": "unknown",
                                 "timestamp": "2026-07-01T10:00:00Z"})
        view = view_of(session)
        self.assertEqual(check_ids(events(view, decisions=(1, 2))), ["D1-C1", "D1-C2", "D1-C3"])
        session = sample("", attached=True, project=False)
        session.pop("claude_project_context")
        self.assertEqual(check_ids(events(view_of(session))), ["D1-C2"])
        session["client"] = "another"
        self.assertEqual(check_ids(events(view_of(session))), ["D1-C1", "D1-C2", "D1-C3"])
        self.assertEqual(check_ids(events(view_of(sample("用 /example-kit 整理附件", attached=True, project=False)))),
                         ["D1-C1", "D1-C2", "D1-C3"])
