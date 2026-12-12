"""Regression tests for pre-L2 L1/M engineering fixes from independent review."""
import json
import tempfile
import unittest
from pathlib import Path

from metrics.evidence import is_execution, step_interval
from metrics.facts import normalize_path
from metrics.m_layer import compute
from metrics.run_steps import run_statistics
from parsers import codex
from parsers.claude_code import _parse_file as parse_claude
from parsers.common import finish_step, make_step
from parsers.kimi_code import _parse_wire as parse_kimi
from parsers.registry import collect
from pipeline.context import branch_context
from pipeline.validate import markdown
from tests.test_codex import event, message, write_trace
from tests.test_l1 import cleaned, fixture
from tests.test_metrics import HOME, session, step, ts, turn


class PreL2Fixes(unittest.TestCase):
    def test_legacy_metadata_flag_survives_the_branch_view(self):
        from semantic.context_builder import build_session_view
        source = fixture("mixed", ["", "keep the visible request"])
        source["turns"][0]["text_observed"] = False
        rows, _ = cleaned(source)
        view = build_session_view(rows, rows[0])
        self.assertEqual([turn.evidence_status for turn in view.turns],
                         ["unscorable_evidence_gap", "scorable"])

    def test_later_human_input_cannot_enter_a_queued_submission(self):
        from semantic.context_builder import build_session_view
        from semantic.l3_judge import _render_episode_prompt
        source = fixture("queue", ["later clarification", "publish"])
        source["turns"][1]["submitted_at"] = "2026-02-01T12:59:59+00:00"
        rows, _ = cleaned(source)
        view = build_session_view(rows, rows[0])
        arc = {"ep_uid":"test:arc", "u_start":1, "u_end":2, "stage":"S4"}
        prompt, _ = _render_episode_prompt(view, arc, [])
        self.assertIn("publish", prompt)
        self.assertNotIn("later clarification", prompt)

    def test_server_queue_does_not_move_a_decision_past_the_result(self):
        from parsers import kimi_code
        from semantic.context_builder import build_session_view
        from semantic.l2_segmenter import _render_window_prompt
        from semantic.l3_judge import _render_episode_prompt
        from tests.test_kimi_alternate import TS, payload, write
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            write(home / ".kimi-code/server/events/session_x.jsonl", [
                {"kind": "journal_header", "version": 1, "epoch": "epoch1", "created_at": TS},
                payload(1, "turn.started", prompt="check", origin={"kind":"user"}, turnId=1),
                payload(2, "tool.call.started", name="Bash", args={"command":"pytest test_pending.py"},
                        toolCallId="check", turnId=1),
                payload(3, "prompt.submitted", promptId="release"),
                payload(4, "tool.result", output="passed", toolCallId="check"),
                payload(5, "turn.started", prompt="release", origin={"kind":"user"}, turnId=2, promptId="release"),
                payload(6, "turn.started", prompt="what happened?", origin={"kind":"user"}, turnId=3),
            ])
            source, = kimi_code.parse(home, {})
            rows, _ = cleaned(source)
        view = build_session_view(rows, rows[0])
        arc = {"ep_uid":"test:arc", "u_start":1, "u_end":2, "stage":"S4"}
        for prompt in (_render_window_prompt(view, view.turns[:2]), _render_episode_prompt(view, arc, [])[0]):
            self.assertNotIn("TEST[ok]", prompt)
            self.assertIn("pending_at_turn_time", prompt)
        self.assertIn("TEST[ok]", _render_episode_prompt(view, dict(arc, u_end=3), [])[0])
        self.assertEqual(rows[0]["turns"][1]["timestamp"], kimi_code.utc(TS + 3))
        self.assertEqual(rows[0]["turns"][1]["delivered_at"], kimi_code.utc(TS + 5))
        # A snapshot created before normalization still carries submitted_at.
        legacy = rows[0]["turns"][1]
        legacy["timestamp"] = legacy.pop("delivered_at")
        older_view = build_session_view(rows, rows[0])
        self.assertNotIn("TEST[ok]", _render_episode_prompt(older_view, arc, [])[0])

    def test_user_selected_kimi_skill_survives_the_real_branch_projection(self):
        from semantic.context_builder import build_session_view
        from semantic.l2_segmenter import _render_window_prompt
        from semantic.l3_judge import _render_episode_prompt
        from tests.test_claude_kimi import wire
        origin = dict(kind="skill_activation", trigger="user-slash",
                      clientMetadata=[{"display_text":"apply it"}])
        source = parse_kimi(Path("sample"), Path("wire.jsonl"), {}, state={}, events=[
            wire("turn.prompt", 1, origin=dict(origin, skillName="style-check", skillSource="user"),
                 input="expanded instructions"),
            wire("turn.prompt", 2, origin=dict(origin, skillName="help", skillSource="builtin"),
                 input="expanded help"),
        ])
        rows, _ = cleaned(source)
        view = build_session_view(rows, rows[0])
        arc = {"ep_uid":"test:arc", "u_start":1, "u_end":2, "stage":"S4"}
        for prompt in (_render_window_prompt(view, view.turns), _render_episode_prompt(view, arc, [])[0]):
            self.assertIn("[HARNESS_CONFIRMED_HUMAN_SKILLS]: style-check", prompt)
            self.assertNotIn("help", prompt)
            self.assertNotIn("expanded instructions", prompt)

    def test_branch_context_execution_evidence_gates_and_run_level_replies(self):
        s = fixture("multi", ["first", "steer", "next"],
                    dates=["2026-02-01T13:00:00Z", "2026-02-01T13:01:00Z", "2026-02-01T13:05:00Z"])
        t0, t1, t2 = s["turns"]
        t0["native_turn_id"] = t1["native_turn_id"] = "run-1"
        t2["native_turn_id"] = "run-2"
        done_step = finish_step(make_step("Write", {"file_path": "/work/a.py"}, t0["timestamp"], "/work", "c1"),
                                "written", False)
        done_step["ended_at"] = "2026-02-01T13:00:20Z"
        late_step = finish_step(make_step("Bash", {"command": "pytest"}, t0["timestamp"], "/work", "c2"),
                                "late ok", False)
        late_step["ended_at"] = "2026-02-01T13:03:00Z"
        t0["steps"] = [done_step, late_step]
        t0["human_gates"] = [{"id": "g1", "kind": "approval", "requested_at": "2026-02-01T13:00:10Z",
                              "resolved_at": "2026-02-01T13:02:00Z", "decision": "approved", "human_resolution": True}]
        s["unassigned_messages"] = [
            {"role": "assistant", "id": "m1", "text": "final run-1 answer",
             "timestamp": "2026-02-01T13:04:00Z", "native_turn_id": "run-1"},
        ]
        rows, _ = cleaned(s)
        # Default UI-strict view still hides unconfirmed receipts.
        strict_t1 = branch_context(rows, "codex", "multi", rows[0]["turns"][1]["event_id"])
        self.assertEqual(strict_t1[0]["steps"][0]["outcome"], "unknown")
        self.assertIsNone(strict_t1[0]["human_gates"][0]["resolved_at"])
        # L2 execution-evidence view keeps completed steps, hides future ones, and surfaces run-level replies.
        exec_t1 = branch_context(rows, "codex", "multi", rows[0]["turns"][1]["event_id"],
                                 include_execution_evidence=True)
        self.assertEqual(exec_t1[0]["steps"][0]["outcome"], "success")
        self.assertEqual(exec_t1[0]["steps"][0]["write_paths"], ["/work/a.py"])
        self.assertEqual(exec_t1[0]["steps"][0]["receipt_visibility"], "backend_returned_only")
        self.assertEqual(exec_t1[0]["steps"][1]["outcome"], "unknown")
        self.assertEqual(exec_t1[0]["steps"][1]["receipt_visibility"], "pending_at_turn_time")
        exec_t2 = branch_context(rows, "codex", "multi", rows[0]["turns"][2]["event_id"],
                                 include_execution_evidence=True)
        self.assertEqual(exec_t2[0]["steps"][1]["outcome"], "success")
        self.assertEqual(exec_t2[0]["human_gates"][0]["decision"], "approved")
        self.assertEqual([m["text"] for m in exec_t2[2]["context_before_messages"]], ["final run-1 answer"])
        self.assertEqual(exec_t2[2]["context_before_messages"][0]["attribution"], "run_level_unassigned")

    def test_codex_decodes_files_apps_browser_and_diff_comment_envelopes(self):
        files_env = ("\n# Files mentioned by the user:\n\n## shot.png: /tmp/shot.png\n\n"
                     "<in-app-browser-context source=\"ambient-ui-state\">hidden</in-app-browser-context>\n\n"
                     "## My request:\n请看这张图")
        browser_env = ("\n# Browser comments:\n\n## User Comment 1\nFile: browser:Title\n"
                       "Page URL: http://localhost:3000/page\nTarget selector: header > h1\n"
                       "Selected text: \"Old Title\"\nComment:\n行距太挤了\n\n"
                       "<in-app-browser-context source=\"ambient-ui-state\">ambient</in-app-browser-context>\n")
        diff_env = ("\n# Diff comments:\n\n## User Comment 1\nFile: pdf:deck.pdf\n"
                    "PDF path: /Users/tester/deck.pdf\nPDF page: 4/10\nComment:\n这里字被切断了\n\n"
                    "## My request:\n\nThe next image shows PDF page 4 at the time of Comment 1.")
        apps_env = "\n# Applications mentioned by the user:\n\n<appshot app=\"Chrome\">tree</appshot>\n\n## My request:\n看窗口"
        bare_req = "\n## My request:\n好了"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_trace(root, [
                event(1, "response_item", message(files_env)),
                event(2, "response_item", message(browser_env)),
                event(3, "response_item", message(diff_env)),
                event(4, "response_item", message(apps_env)),
                event(5, "response_item", message(bare_req)),
            ])
            s, = codex.parse(root, {})
            self.assertEqual([t["user_text"] for t in s["turns"]],
                             ["请看这张图", "行距太挤了", "这里字被切断了", "看窗口", "好了"])
            self.assertIn("/tmp/shot.png", s["turns"][0]["attached_files"])
            self.assertEqual(s["turns"][1]["answer_parts"][0]["kind"], "browser_comment")
            self.assertEqual(s["turns"][1]["answer_parts"][0]["selector"], "header > h1")
            self.assertEqual(s["turns"][2]["answer_parts"][0]["kind"], "diff_comment")
            self.assertIn("/Users/tester/deck.pdf", s["turns"][2]["attached_files"])

    def test_codex_deduplicates_wire_and_projected_unassigned_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_trace(root, [
                event(0, "event_msg", {"type": "task_started", "turn_id": "r1"}),
                event(1, "response_item", dict(message("one"), id="u1")),
                event(2, "response_item", dict(message("two"), id="u2")),
                event(3, "response_item", dict(message("shared reply", "assistant"), id="w1")),
                event(3, "event_msg", {"type": "item_completed", "turn_id": "r1",
                                       "item": {"type": "AgentMessage", "id": "p1", "text": "shared reply"}}),
            ])
            s, = codex.parse(root, {})
            self.assertEqual([m["text"] for m in s["unassigned_messages"]], ["shared reply"])

    def test_claude_conflict_stays_scoped_and_out_of_order_usage_gets_time_bound(self):
        rows = [
            dict(type="user", uuid="u1", parentUuid=None, sessionId="s", promptId="p1",
                 timestamp="2026-06-09T11:00:00Z", message={"content": "first"}),
            dict(type="assistant", uuid="a1", parentUuid="u1", sessionId="s",
                 timestamp="2026-06-09T11:00:05Z",
                 message={"id": "m1", "model": "claude-opus-4-8", "stop_reason": "end_turn",
                          "content": [{"type": "tool_use", "id": "c1", "name": "Read", "input": {}}],
                          "usage": {"input_tokens": 10, "cache_read_input_tokens": 0,
                                    "cache_creation_input_tokens": 0, "output_tokens": 5}}),
            dict(type="user", uuid="r1", parentUuid="a1", sessionId="s", promptId="p1",
                 sourceToolAssistantUUID="a1", timestamp="2026-06-09T11:00:06Z",
                 message={"content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}]}),
            dict(type="user", uuid="u2", parentUuid="r1", sessionId="s", promptId="p2",
                 timestamp="2026-06-09T11:01:00Z", message={"content": "second"}),
            dict(type="assistant", uuid="a2", parentUuid="u2", sessionId="s",
                 timestamp="2026-06-09T11:01:05Z",
                 message={"id": "m2", "model": "claude-opus-4-8", "stop_reason": "end_turn",
                          "content": [{"type": "tool_use", "id": "c2", "name": "Bash", "input": {}}]}),
            dict(type="user", uuid="r2", parentUuid="a2", sessionId="s", promptId="p-notify",
                 sourceToolAssistantUUID="a2", timestamp="2026-06-09T11:01:06Z",
                 message={"content": [{"type": "tool_result", "tool_use_id": "c2", "content": "ok"}]}),
            # Out-of-order parent row producing unallocated usage with parent timestamp.
            dict(type="assistant", uuid="a_late", parentUuid="future_parent", sessionId="s",
                 timestamp="2026-06-09T11:02:10Z",
                 message={"id": "m3", "model": "claude-opus-4-8", "content": [{"type": "text", "text": "hi"}],
                          "usage": {"input_tokens": 100, "cache_read_input_tokens": 0,
                                    "cache_creation_input_tokens": 0, "output_tokens": 20}}),
            dict(type="user", uuid="future_parent", parentUuid="r2", sessionId="s", isMeta=True,
                 timestamp="2026-06-09T11:02:00Z", message={"content": "meta"}),
        ]
        s = parse_claude(Path("s.jsonl"), {}, {}, set(), records=rows)
        # Turn 1 stays exact even though Turn 2 had a promptId mismatch!
        s["turns"][0]["tool_history_status"] = "complete"
        s["turns"][1]["tool_history_status"] = "complete"
        stats = run_statistics([s])
        by_run = {r["run_id"]: r["step_count_status"] for r in stats["runs"]}
        self.assertEqual(by_run["p1"], "exact")
        self.assertEqual(by_run["p2"], "unknown")
        self.assertEqual(s["turns"][1]["steps"][0]["candidate_native_turn_ids"], ["p-notify", "p2"])
        self.assertEqual(s["unattributed_usage_by_message"]["m3"]["request_not_before"],
                         "2026-06-09T11:02:00.000000+00:00")

    def test_kimi_multi_input_run_gets_complete_run_tool_history_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "sess"
            wire = folder / "agents" / "main" / "wire.jsonl"
            wire.parent.mkdir(parents=True)
            lines = [
                {"type": "metadata", "protocol_version": "1.5"},
                {"type": "turn.prompt", "time": "2026-06-01T00:00:00Z", "turnId": 1, "origin": {"kind": "user"}, "input": "start"},
                {"type": "context.append_loop_event", "time": "2026-06-01T00:00:02Z",
                 "event": {"type": "tool.call", "turnId": 1, "toolCallId": "c1", "name": "Read", "args": {"path": "/a"}}},
                {"type": "turn.steer", "time": "2026-06-01T00:00:03Z", "turnId": 1, "origin": {"kind": "user"}, "input": "also check b"},
                {"type": "context.append_loop_event", "time": "2026-06-01T00:00:04Z",
                 "event": {"type": "tool.result", "turnId": 1, "toolCallId": "c1", "result": {"output": "ok", "isError": False}}},
                {"type": "turn.ended", "time": "2026-06-01T00:00:05Z", "turnId": 1},
            ]
            wire.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
            s = parse_kimi(folder, wire, {})
            self.assertEqual([t["run_tool_history_status"] for t in s["turns"]], ["complete", "complete"])
            stats = run_statistics([s])
            self.assertEqual(stats["total"]["exact"]["runs"], 1)
            self.assertEqual(stats["total"]["exact"]["human_inputs"], 2)
            self.assertEqual(stats["total"]["exact"]["observed_steps"], 1)

    def test_generic_sessions_folder_on_desktop_stays_unverified(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            corpus = home / "Desktop" / "downloaded_corpus" / "sessions"
            corpus.mkdir(parents=True)
            (corpus / "examples.json").write_text(json.dumps({"messages": [
                {"role": "user", "content": "example prompt", "timestamp": "2026-03-02T00:00:00Z"},
                {"role": "assistant", "content": "example reply", "timestamp": "2026-03-02T00:01:00Z"},
            ]}))
            rows, _ = collect(home, [], Path(tmp) / "out")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["ownership_status"], "unverified")

    def test_wrapped_empty_write_stdin_launch_receipts_and_long_servers_excluded(self):
        empty_poll = make_step("exec", 'const r = await tools.write_stdin({session_id:1,chars:"",yield_time_ms:1000}); text(r)',
                               ts(0), HOME, "p1")
        real_input = make_step("exec", 'const r = await tools.write_stdin({session_id:1,chars:"\\u0003",yield_time_ms:1000}); text(r)',
                               ts(1), HOME, "p2")
        self.assertFalse(is_execution(empty_poll))
        self.assertTrue(is_execution(real_input))
        for literal in ('session_id:1,chars:""', "'chars':'',session_id:1", 'session_id:1,"chars":`` '):
            self.assertFalse(is_execution(make_step("exec", f"await tools.write_stdin({{{literal}}})", ts(0), HOME)))
        self.assertTrue(is_execution(make_step("exec", 'await tools.write_stdin({session_id:1,chars:"go",otherchars:"",x:2})',
                                               ts(0), HOME)))

        launched = finish_step(make_step("exec", 'text(await tools.request_preview({}))', ts(0), HOME, "l1"),
                               "Script running with cell ID 87\nWall time 1.0 seconds\nOutput:\n")
        launched.update(start_observed=True, ended_at=ts(36000))
        self.assertIs(launched["end_observed"], False)
        self.assertIsNone(step_interval(launched))

        dev_server = finish_step(make_step("exec_command", {"cmd": "npm start"}, ts(0), HOME, "s1"),
                                 "Process exited with code 137")
        dev_server.update(start_observed=True, ended_at=ts(7200))
        self.assertIsNone(step_interval(dev_server))
        short_server = dict(dev_server, ended_at=ts(120))
        self.assertEqual(step_interval(short_server), (0.0 + 1767225600.0, 120.0 + 1767225600.0))

    def test_windows_paths_normalize_in_m3_and_m5(self):
        self.assertEqual(normalize_path(r"C:\Users\u\repo", None, r"C:\Users\u"), "C:/Users/u/repo")
        self.assertEqual(normalize_path(r"src\app.py", r"C:\Users\u\repo", r"C:\Users\u"), "C:/Users/u/repo/src/app.py")
        s = session("win", turn(0, step(1, write=[r"src\app.py"])),
                    workspace=r"C:\Users\u\repo", source_home=r"C:\Users\u")
        raw, _ = compute([s], home=r"C:\Users\u")
        self.assertEqual(raw["M3"]["workspaces_count"], 1)
        self.assertEqual(raw["M3"]["sessions_without_workspace"], 0)
        self.assertEqual(raw["M3"]["file_write_operations"], 1)

    def test_m5_midline_skill_tag_excludes_automemory_secrets_and_false_handoffs(self):
        skill_path = HOME + "/.codex/skills/hatch-pet/SKILL.md"
        auto_mem = HOME + "/.claude/projects/-Users-tester-proj/memory/MEMORY.md"
        secret_key = HOME + "/.codex/skills/demo/.key"
        s1 = session("01a08fe8-a758-7af3", turn(0,
                     step(1, write=[auto_mem, secret_key, "CLAUDE.md", "templates/guide.md"])),
                     title="elsewhere-news")
        # s2 has legacy prefix + mid-text skill tag, path containing s1's id, and quoted slug.
        s2 = session("s2", turn(10, step(11, read=[skill_path, "CLAUDE.md"]),
                     text=f"# Files mentioned by the user:\n\n## a.png: /tmp/a.png\n\n## My request:\n用 [$hatch-pet]({skill_path}) 生成，刚添加了“elsewhere-news”技能"),
                     turn(20, text="看这张 /Users/tester/.codex/generated_images/01a08fe8-a758-7af3/out.png"))
        raw, _ = compute([s1, s2], home=HOME)
        m5 = raw["M5"]
        # Auto-memory and .key are excluded from maintained assets.
        self.assertEqual(m5["asset_maintenance_count"]["unique_paths"], 2)
        # Unrequested CLAUDE.md read does NOT count as cross-session reuse.
        self.assertEqual(m5["codify_to_reuse_conversion"]["unique_reused_paths"], 0)
        # Mid-text [$hatch-pet] matches same-turn SKILL.md read!
        self.assertEqual(m5["skill_and_script_reuse"]["human_requested_and_observed_sessions"], 1)
        # Neither path-embedded UUID nor quoted skill slug triggers handoff.
        self.assertEqual(m5["cross_session_handoff_ratio"]["sessions"], 0)

    def test_validation_markdown_preserves_cents(self):
        raw, _ = compute([], home=HOME)
        md = markdown([{"name": "cost", "observed": 15498.06, "expected": 15498.06, "passed": True}], raw, {})
        self.assertIn("| 15498.06 | 15498.06 |", md)

    def test_codex_deduplicates_files_envelope_with_image_blocks_and_preserves_turn_usage(self):
        files_env = "\n# Files mentioned by the user:\n\n## shot.png: /tmp/shot.png\n\n## My request:\n修一下按钮"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_trace(root, [
                event(0, "event_msg", {"type": "task_started", "turn_id": "r1"}),
                event(1, "response_item", {
                    "type": "message", "role": "user",
                    "content": [
                        {"type": "input_text", "text": files_env},
                        {"type": "input_text", "text": '<image name=[Image #1] path="/tmp/shot.png">'},
                        {"type": "input_image"},
                        {"type": "input_text", "text": "</image>"},
                    ],
                }),
                event(1, "event_msg", {"type": "user_message", "message": files_env, "local_images": ["/tmp/shot.png"]}),
                event(2, "token_usage_record", {
                    "turn_id": "r1", "model": "gpt-6-astra",
                    "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
                    "thread_token_usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
                }),
            ])
            s, = codex.parse(root, {})
            self.assertEqual(len(s["turns"]), 1)
            self.assertEqual(s["turns"][0]["user_text"], "修一下按钮")
            self.assertEqual(len(s["turns"][0].get("usage_events") or []), 1)

    def test_file_uri_normalization_and_ascii_slash_command(self):
        from metrics.assets import declared_skills
        self.assertEqual(normalize_path("file:/Users/u/scripts/a.py", "/Users/u/proj", "/Users/u"),
                         "/Users/u/scripts/a.py")
        self.assertEqual(normalize_path("file:///Users/u/scripts/a.py", "/Users/u/proj", "/Users/u"),
                         "/Users/u/scripts/a.py")
        self.assertEqual(normalize_path("file:///C:/Users/u/a.py", r"C:\Users\u", r"C:\Users\u"),
                         "C:/Users/u/a.py")
        self.assertEqual(declared_skills({"user_text": "/topics这页有些小的前端改动"}), ({}, None))
        self.assertEqual(declared_skills({"user_text": "/review check this"}), ({}, "review"))


if __name__ == "__main__":
    unittest.main()
