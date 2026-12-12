"""Revision acceptance cases using the same entry point as the command-line runner."""
import unittest

from metrics.m_layer import compute, summary
from tests.test_metrics import HOME, session, step, ts, turn


class EvidenceMetrics(unittest.TestCase):
    def test_workspace_counts_use_the_source_machine_when_replayed(self):
        rows = [session("home", turn(0), workspace=HOME, source_home=HOME),
                session("project", turn(4), workspace=HOME + "/project", source_home=HOME)]
        original, _ = compute(rows, home=HOME)
        replayed, _ = compute(rows, home="/Users/someone-else")
        self.assertEqual(replayed["M3"], original["M3"])
        self.assertEqual(replayed["M3"]["workspaces_count"], 1)
        self.assertEqual(replayed["M3"]["sessions_without_workspace"], 1)

    def test_windows_home_does_not_become_a_project_after_path_normalization(self):
        home = r"C:\Users\tester"
        rows = [session("home", turn(0), workspace=home, source_home=home),
                session("root", turn(2), workspace="C:/", source_home=home),
                session("repo", turn(4), workspace=home + r"\project", source_home=home)]
        raw, _ = compute(rows, home="/Users/someone-else")
        self.assertEqual(raw["M3"]["workspaces"], {"C:/Users/tester/project": 1})
        self.assertEqual(raw["M3"]["sessions_without_workspace"], 2)

    def test_m2_reports_the_same_steps_with_full_or_missing_timing_evidence(self):
        sparse = turn(0, step(2), step(140), secs=160)
        sparse.update(native_turn_id="run", event_id="event")
        sparse.pop("completed_at")
        full = dict(sparse, completed_at=ts(160), autonomy_boundary_status="complete",
                    human_gates=[{"id": "approve", "requested_at": ts(18), "resolved_at": ts(137),
                                  "decision": "approved", "human_resolution": True}],
                    model_intervals=[{"started_at": ts(1), "ended_at": ts(16), "evidence": "native_model_request"},
                                     {"started_at": ts(138), "ended_at": ts(150), "evidence": "native_model_request"}])
        raw, card = compute([session("s", full)], home=HOME)
        sparse_raw, sparse_card = compute([session("s", sparse)], home=HOME)
        self.assertEqual(raw["M2"], sparse_raw["M2"])
        self.assertEqual(card["指令与执行"], sparse_card["指令与执行"])
        self.assertEqual(card["指令与执行"]["完整运行的每条真人输入平均步数"], 2)
        self.assertEqual(raw["M2"]["step_count"]["max"], 2)
        self.assertTrue({"elapsed_seconds", "longest_turn", "max_autonomous_turn", "autonomy"}.isdisjoint(raw["M2"]))
        self.assertEqual(set(raw["M2"]["max_steps_turn"]), {
            "session_id", "client", "event_id", "turn_index", "user_message_id", "step_count", "observed_step_count"})
        # A card regenerated from an older raw snapshot follows today's display contract.
        raw["M2"]["autonomy"] = {"longest_segment": {"verified_execution_seconds": 15}, "coverage": {"verified_segments": 2}}
        display = summary(raw)["指令与执行"]
        self.assertNotIn("最长可核实自主执行时长", display)
        self.assertNotIn("可核实自主执行段数", display)

    def test_three_state_tool_presence_and_per_metric_coverage(self):
        full = session("one", turn(0, step(2)))
        partial_turn = turn(10, step(11))
        partial_turn["tool_history_status"] = "partial"
        partial_turn.pop("completed_at")
        empty = session("empty", turn(20))
        unknown = session("legacy", turn(30))
        unknown["turns"][0].pop("tool_history_status")
        raw, _ = compute([full, session("partial", partial_turn), empty, unknown], home=HOME)
        self.assertEqual(raw["M1"]["tool_use"], {"sessions_with_calls": 2, "sessions_without_calls": 1,
                                                  "sessions_unknown": 1, "denominator": 3, "ratio": 2/3})
        m = raw["M2"]
        self.assertEqual(m["step_count"], {"n": 1, "median": 1, "p90": 1, "max": 1})
        self.assertEqual(m["coverage"]["step_count_lower_bounds"], 1)
        observed = next(item for item in m["per_execution_turn"] if item["session_id"] == "partial")
        self.assertIsNone(observed["step_count"])
        self.assertEqual(observed["observed_step_count"], 1)

    def test_m4_uses_observed_execution_intervals_and_excludes_pauses(self):
        a = turn(0, step(0, ended_at=ts(20)), step(2, ended_at=ts(8)),
                 step(3, is_control_only=True), secs=30)
        a["pause_intervals"] = [{"started_at":ts(5), "ended_at":ts(15)}]
        b = turn(0, step(5, ended_at=ts(15)), secs=16)
        c = turn(0, step(2, state="error", ended_at=ts(4)), secs=10)
        raw, _ = compute([session("A", a), session("B", b), session("C", c)], home=HOME)
        m = raw["M2"]
        self.assertEqual(m["max_steps_turn"]["step_count"], 2)
        self.assertEqual(raw["M4"]["parallel_seconds"], 2)
        self.assertEqual(raw["M4"]["observed_execution_seconds"], 20)
        self.assertEqual(raw["M4"]["parallel_time_ratio"], .1)
        self.assertEqual(raw["M4"]["peak_concurrent_agents"], 2)
        self.assertEqual(raw["M1"]["error_steps"], 1)
        self.assertNotIn("error_rate_comparison", raw["M4"])

    def test_uncertain_turn_owner_stays_in_session_totals(self):
        unowned = step(5, ended_at=ts(8))
        a = session("A",turn(0),unassigned_steps=[unowned])
        raw, _ = compute([a], home=HOME)
        self.assertEqual(raw["M1"]["attempted_steps"],1)
        self.assertEqual(raw["M1"]["steps_unassigned_to_turn"],1)
        self.assertEqual(raw["M2"]["step_count"]["n"],0)
        self.assertEqual(raw["M4"]["observed_execution_seconds"],3)

    def test_points_do_not_prove_parallel_or_wait_duration(self):
        a = session("A", turn(0,step(1, start_observed=False, ended_at=ts(20))),turn(20))
        b = session("B", turn(5),substantive=False)
        raw, _ = compute([a,b], home=HOME)
        self.assertEqual(raw["M4"]["interleaved_session_ratio"],1)
        self.assertEqual(raw["M4"]["concurrent_10min_buckets"],1)
        self.assertIsNone(raw["M4"]["parallel_seconds"])

    def test_workspaces_include_pure_chat_and_material_sessions_do_not_sum_to_one(self):
        draft = {"id":"doc1", "scope":"service/tenant", "kind":"document", "action":"write"}
        sheet = {"id":"sheet1", "scope":"service/tenant", "kind":"spreadsheet", "action":"write"}
        a = session("A",turn(0,step(1,material_objects=[draft,sheet,draft]), step(2,material_objects=[draft])))
        raw, _ = compute([a,session("B",turn(4),substantive=False),session("C",turn(8),substantive=False),
                          session("D",turn(12),workspace="")], home=HOME)
        self.assertEqual(raw["M3"]["workspaces_count"],1)
        self.assertEqual(raw["M3"]["repeated_workspaces_count"],1)
        self.assertEqual(raw["M3"]["sessions_without_workspace"],1)
        self.assertEqual(raw["M3"]["material_session_counts"]["docs_content"],1)
        self.assertEqual(raw["M3"]["material_session_counts"]["data_tables"],1)
        self.assertEqual(raw["M3"]["file_write_operations"],3)

    def test_native_remote_objects_from_tool_arguments(self):
        from parsers.common import make_step, finish_step
        from pipeline.inputs import prepare_sources
        edit = make_step("mcp__codex_apps__google_drive_batch_update_document",
                         {"document_url":"https://docs.google.com/document/d/opaque123/edit",
                          "requests":[{"insertText":{"text":"abc","location":{"index":1}}}]},
                         ts(1), HOME+"/project", "edit-1")
        finish_step(edit, {"replies":[{}]}, failed=False)
        raw_session = session("online",turn(0,edit))
        prepared, _, _ = prepare_sources([raw_session], HOME)
        self.assertEqual(edit["material_objects"], [{"scope":"google_drive", "id":"opaque123",
                                                   "kind":"document", "action":"write"}])
        raw, _ = compute(prepared,home=HOME)
        self.assertEqual(raw["M3"]["material_session_counts"]["docs_content"],1)

    def test_asset_reuse_unique_objects_attribution_and_censoring(self):
        write = session("write",turn(0,*[step(i,write=["templates/interview.md"]) for i in range(1,11)],
                                     step(11,write=["docs/article.md"])))
        human = session("human",turn(20,step(21,read=["templates/interview.md"]),
                                      text="请使用 `templates/interview.md` 准备访谈"))
        agent = session("agent",turn(30,step(31,read=["templates/interview.md"],initiator="agent"),
                                     step(32,read=["AGENTS.md"],is_system_injected=True)))
        unlinked = session("uncertain",turn(40,step(41,read=["templates/interview.md"])))
        recent = session("end",turn(100,step(101,write=["templates/today.md"])))
        raw, _ = compute([write, human, agent, unlinked, recent], home=HOME)
        m = raw["M5"]
        self.assertEqual(m["asset_maintenance_count"]["file_write_operations"],11)
        self.assertEqual(m["asset_maintenance_count"]["unique_paths"],2)
        reuse = m["skill_and_script_reuse"]["top"][0]
        self.assertEqual(reuse["receipt_sessions_by_initiator"], {"human":1, "agent":1, "unknown":1})
        self.assertEqual(reuse["sessions"],3)
        self.assertTrue(reuse["repeated_across_sessions"])
        self.assertEqual(m["codify_to_reuse_conversion"]["unique_reused_paths"],1)
        self.assertEqual(m["codify_to_reuse_conversion"]["insufficient_followup"],1)
        self.assertTrue({"ratio", "denominator"}.isdisjoint(m["codify_to_reuse_conversion"]))
        methods = m["skill_and_script_reuse"]
        self.assertEqual(methods["receipt_sessions_by_initiator"], {"human":1, "agent":1, "unknown":1})
        self.assertEqual(methods["human_requested_and_observed_sessions"], 1)
        self.assertTrue({"ratio", "denominator", "skill_only_ratio"}.isdisjoint(methods))

    def test_method_must_match_a_request_in_the_same_turn(self):
        path = "templates/interview.md"
        original_home = "/Users/origin"
        absolute = original_home + "/" + path
        request = "请使用 `~/" + path + "`"
        matched = session("matched", turn(0, step(1, read=[absolute]), text=request))
        matched["source_home"] = original_home
        later = session("later", turn(10, text=request), turn(20, step(21, read=[absolute])))
        later["source_home"] = original_home
        quotes = session("quotes", turn(30, step(31, read=[absolute]), text="示例\n```\n" + request + "\n```"))
        unmatched = session("outside", turn(40,text=request))
        unmatched["unassigned_steps"] = [step(41, read=[absolute])]
        unmatched["source_home"] = original_home
        partial = session("partial", turn(50, text="继续"))
        partial["turns"][0]["tool_history_status"] = "unknown"
        observed, _ = compute([matched,later,quotes,unmatched,partial],home=HOME)
        methods = observed["M5"]["skill_and_script_reuse"]
        self.assertEqual(methods["sessions"], 4)
        self.assertEqual(methods["human_request_sessions"], 3)
        self.assertEqual(methods["human_requested_and_observed_sessions"], 1)
        self.assertEqual(methods["receipt_sessions_by_initiator"], {"human":1, "agent":0, "unknown":3})
        self.assertEqual((methods["unknown_sessions"], methods["sessions_without_observed_call"]), (1, 0))

    def test_temporary_files_do_not_become_maintained_assets(self):
        scratch = ["/tmp/task/SKILL.md", "/private/tmp/t/templates/a.md",
                   "/var/folders/ab/cd/T/interview/README.md", "/var/tmp/test/scripts/work.py",
                   "C:/Users/example/AppData/Local/Temp/product/templates/doc.md"]
        write = step(1, write=scratch + ["templates/permanent.md"])
        write["material_objects"] = [{"kind":"file", "id":"/tmp/task/instructions.txt",
                                      "asset_kind":"template", "action":"write"}]
        read = step(11, read=scratch + ["templates/permanent.md"])
        raw, _ = compute([session("first",turn(0,write)), session("second",turn(10,read))],home=HOME)
        assets = raw["M5"]
        self.assertEqual(assets["asset_maintenance_count"]["unique_paths"], 1)
        self.assertEqual(assets["asset_maintenance_count"]["file_write_operations"], 1)
        self.assertEqual(assets["codify_to_reuse_conversion"]["unique_reused_paths"], 1)

    def test_explicit_method_path_must_match_the_receipt(self):
        intended = HOME + "/skills/common/SKILL.md"
        alternate = HOME + "/other/skills/common/SKILL.md"
        conflicting = turn(0, step(1, read=[alternate]), text=f"[$common]({intended})")
        script = turn(10, step(11, invoked=["convert.py"]), text="请执行 `convert.py`")
        raw, _ = compute([session("different", conflicting), session("script", script)], home=HOME)
        methods = raw["M5"]["skill_and_script_reuse"]
        self.assertEqual(methods["human_request_sessions"], 2)
        self.assertEqual(methods["human_requested_and_observed_sessions"], 1)
        self.assertEqual(methods["receipt_sessions_by_initiator"], {"human":1, "agent":0, "unknown":1})

    def test_pure_text_handoff_and_an_unrelated_read(self):
        a = session("original-1234567",turn(0,text="写一份采访提纲"),substantive=False)
        b = session("resume",turn(10,text="接续会话 original-1234567"),substantive=False)
        c = session("scan",turn(20,step(21,read=["README.md"]),text="看下项目"))
        raw, _ = compute([a,b,c],home=HOME)
        h = raw["M5"]["cross_session_handoff_ratio"]
        self.assertEqual((h["sessions"],h["denominator"]),(1,3))
        self.assertEqual(h["by_session"]["codex/resume"],{"prior_session_id":1})
