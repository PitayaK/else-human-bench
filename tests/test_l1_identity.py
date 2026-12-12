import copy
import unittest
from datetime import datetime, timezone

from parsers.common import finish_step, make_step, usage
from pipeline.context import branch_context
from pipeline.l1_clean import clean
from pipeline.source_records import mirrors
from tests.test_l1 import cleaned, fixture


class EventIdentity(unittest.TestCase):
    def test_mirror_completion_never_borrows_the_launch_timestamp(self):
        for completed_at in (None, "2026-02-01T13:00:20Z"):
            a = fixture("same", ["inspect", "release"], source_path="/store")
            launch = a["turns"][0]
            launch.update(user_message_id="u", assistant_text="full primary message")
            a["turns"][1]["user_message_id"] = "v"
            b = copy.deepcopy(a)
            b["turns"][0]["assistant_text"] = ""
            step = make_step("exec_command", {"cmd":"pytest"}, launch["timestamp"], "/work", "check")
            pending = finish_step(dict(step), {"session_id": 7, "exit_code": None})
            pending["ended_at"] = "2026-02-01T13:00:05Z"
            launch["steps"] = [pending]
            done = finish_step(dict(step), {"exit_code": 0})
            if completed_at:
                done["ended_at"] = completed_at
            b["turns"][0]["steps"] = [done]
            records, _ = mirrors([a, b])
            rows, _ = cleaned(*records)
            path = branch_context(rows, "codex", "same", rows[0]["turns"][1]["event_id"],
                                  at_submission=True, include_execution_evidence=True)
            self.assertEqual(path[0]["steps"][0]["outcome"], "success" if completed_at else "unknown")
            self.assertEqual(rows[0]["turns"][0]["steps"][0].get("ended_at"), completed_at)

    def test_disagreeing_mirror_receipts_cannot_prove_a_successful_write(self):
        from metrics.m_layer import compute
        a = fixture("same", ["prompt"], source_path="/store")
        turn = a["turns"][0]
        turn["user_message_id"] = "one"
        step = make_step("Write", {"file_path":"README.md"}, turn["timestamp"], "/work", "change")
        turn["steps"] = [finish_step(step, "ok", failed=False)]
        b = copy.deepcopy(a)
        finish_step(b["turns"][0]["steps"][0], "failed", failed=True)
        for order in ((a,b), (b,a), (a,b,a)):
            records, _ = mirrors([copy.deepcopy(r) for r in order])
            rows, _ = cleaned(*records)
            step, = rows[0]["turns"][0]["steps"]
            self.assertEqual(step["outcome"], "unknown")
            self.assertTrue(step["mirror_outcome_conflict"])
            raw, _ = compute(rows)
            self.assertEqual(raw["M1"]["steps_without_outcome"], 1)
            self.assertEqual(raw["M3"]["file_write_operations"], 0)

    def test_mirrors_merge_only_identified_loose_calls_and_count_assigned_once(self):
        a = fixture("same", ["prompt"], source_path="/store")
        t = a["turns"][0]
        t.update(user_message_id="one", native_turn_id="run", tool_history_status="complete",
                 run_tool_history_status="complete", assistant_text="more detailed")
        def call(cid, run="run"):
            item = make_step("Read", {"file_path":"doc.md"}, t["timestamp"], "/work", cid)
            item["native_turn_id"] = run
            return item
        b = copy.deepcopy(a)
        b["turns"][0].update(assistant_text="", run_tool_history_status="partial", tool_history_status="partial")
        t["steps"] = [call("already-assigned")]
        a["unassigned_steps"] = [call("in-both"), call("only-left")]
        b["unassigned_steps"] = [finish_step(call("already-assigned"),"ok"), call("in-both"),
                                 call("only-right"), call(None)]
        for order in ((a,b),(b,a)):
            records, _ = mirrors(copy.deepcopy(order))
            keep = records[0]
            self.assertEqual([s["call_id"] for s in keep["turns"][0]["steps"]], ["already-assigned"])
            self.assertEqual(keep["turns"][0]["steps"][0]["outcome"], "success")
            self.assertEqual(sorted(s["call_id"] for s in keep["unassigned_steps"]),
                             ["in-both", "only-left", "only-right"])
            self.assertEqual(len(keep["unverified_mirror_steps"]), 1)
            self.assertEqual(keep["turns"][0]["run_tool_history_status"], "partial")

    def test_mirrored_loose_call_with_conflicting_native_run_is_quarantined(self):
        a = fixture("same", ["prompt"], source_path="/store")
        t = a["turns"][0]
        t.update(user_message_id="one", native_turn_id="run-a", tool_history_status="complete")
        b = copy.deepcopy(a)
        step = make_step("Read", {"file_path":"doc.md"}, t["timestamp"], "/work", "same-call")
        t["steps"] = [dict(step,native_turn_id="run-a")]
        b["unassigned_steps"] = [dict(step,native_turn_id="run-b")]
        records, _ = mirrors([a,b])
        self.assertEqual(records[0]["unassigned_steps"], [])
        self.assertTrue(records[0]["turns"][0]["steps"][0]["run_boundary_conflict"])
        self.assertEqual(records[0]["turns"][0]["run_tool_history_status"], "partial")

    def test_distinct_mirror_calls_in_two_partial_views_do_not_make_an_exact_run(self):
        from metrics.run_steps import run_statistics
        a = fixture("same", ["prompt"], source_path="/store")
        a["turns"][0].update(native_turn_id="r", user_message_id="one", tool_history_status="complete")
        b = copy.deepcopy(a)
        for session, cid in ((a,"first"), (b,"second")):
            step = make_step("Read", {"file_path":"x"}, session["started_at"], "/work", cid)
            session["unassigned_steps"] = [dict(step, native_turn_id="r")]
        merged, _ = mirrors([a,b])
        run, = run_statistics(merged)["runs"]
        self.assertEqual((run["run_only_steps"], run["step_count_status"]), (2, "positive_lower_bound"))

    def test_conflicting_mirror_input_owners_retain_one_run_level_call(self):
        a = fixture("same", ["first", "second"], source_path="/store")
        for idx, turn in enumerate(a["turns"]):
            turn.update(native_turn_id="r", user_message_id=str(idx), run_tool_history_status="complete")
        b = copy.deepcopy(a)
        step = make_step("Read", {"file_path":"x"}, a["started_at"], "/work", "shared")
        a["turns"][0]["steps"] = [dict(step)]
        b["turns"][1]["steps"] = [dict(step)]
        b["unassigned_steps"] = [dict(step,native_turn_id="r")]
        merged, _ = mirrors([a,b])
        self.assertEqual(sum(len(t["steps"]) for t in merged[0]["turns"]), 0)
        loose, = merged[0]["unassigned_steps"]
        self.assertTrue(loose["mirror_turn_owner_conflict"])
        self.assertEqual(loose["native_turn_id"], "r")

    def test_same_event_mirrors_retain_a_decision_request_from_either_view(self):
        a = fixture("same", ["prompt"], source_path="/store")
        a["turns"][0].update(user_message_id="one", autonomy_boundary_status="complete")
        b = copy.deepcopy(a)
        a["turns"][0]["assistant_text"] = "a fuller view of the same message"
        b["turns"][0]["human_gates"] = [{"kind":"question","id":"q","requested_at":b["started_at"]}]
        found, _ = mirrors([a, b])
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["turns"][0]["human_gates"][0]["id"], "q")

    def test_identical_runs_never_merge_from_similarity(self):
        a = fixture("jan", ["do this carefully", "measure it a second time", "wrap it up"])
        b = fixture("feb", [t["user_text"] for t in a["turns"]])
        for left, right in zip(a["turns"], b["turns"]):
            left["assistant_text"] = right["assistant_text"] = "This is a long standard confirmation."
        b["turns"][-1]["assistant_text"] = "A completely different result."
        rows, audit = cleaned(a, b)
        self.assertEqual(sum(s["human_turn_count"] for s in rows), 6)
        self.assertEqual(audit["possible_content_duplicates_retained"][0]["matching_prompts"], 3)

    def test_fork_views_count_once_keep_both_native_receipts(self):
        a = fixture("original", ["pitch an idea", "approve A"])
        b = fixture("branch", ["pitch an idea", "approve B"], forked_from_id="original")
        for s, answer, call in ((a,"first proposal","call-A"),(b,"second proposal","call-B")):
            turn, tail = s["turns"]
            turn.update(user_message_id="c8e5d64b-3682-4f75-93d3-3affc859d759",
                        assistant_text=answer, messages=[dict(id=call,role="assistant",text=answer,
                                                             parent_id="c8e5d64b-3682-4f75-93d3-3affc859d759")])
            tail["parent_message_id"] = call
            step = finish_step(make_step("Read", {"file_path":call}, turn["timestamp"], "/work", call), answer, False)
            step["parent_message_id"] = call
            turn["steps"].append(step)
        rows, _ = cleaned(b, a)
        by_id = {s["session_id"]:s for s in rows}
        self.assertEqual(sum(s["human_turn_count"] for s in rows),3)
        self.assertEqual(sum(s["total_steps"] for s in rows),2)
        for sid, answer, call in (("original","first proposal","call-A"), ("branch","second proposal","call-B")):
            s = by_id[sid]
            path = branch_context(rows, "codex", sid, s["turns"][-1]["event_id"])
            self.assertEqual([row["user_text"] for row in path], ["pitch an idea",s["turns"][-1]["user_text"]])
            self.assertEqual(path[0]["assistant_text"], answer)
            self.assertEqual([st["call_id"] for st in path[0]["steps"]], [call])
            self.assertNotIn("result",path[0]["steps"][0])

    def test_context_can_reach_an_owner_outside_the_window(self):
        s = fixture("keep", ["old", "new"], dates=["2025-01-01T01:00:00Z", "2026-01-01T00:00:00Z"])
        rows, _ = clean([s], home="/work", since=datetime(2026,1,1,tzinfo=timezone.utc))
        self.assertEqual(rows[0]["human_turn_count"], 1)
        path = branch_context(rows, "codex", "keep", rows[0]["turns"][0]["event_id"])
        self.assertEqual([t["user_text"] for t in path], ["old","new"])

    def test_async_late_receipt_hidden_in_earlier_view(self):
        s = fixture("async", ["check A","work on B"])
        turn = s["turns"][0]
        turn["messages"] = [dict(role="assistant",text="secret later answer",timestamp="2026-02-01T13:04:00Z")]
        turn["steps"] = [dict(tool_name="test", timestamp=turn["timestamp"], ended_at="2026-02-01T13:03:00Z",
                              result_ref="private-payload", result="later", is_error=False, outcome="success")]
        rows,_ = cleaned(s)
        view = branch_context(rows, "codex", "async", rows[0]["turns"][1]["event_id"])
        self.assertEqual(view[0]["assistant_text"],"")
        self.assertNotIn("result_ref",view[0]["steps"][0])
        self.assertNotIn("result",view[0]["steps"][0])

    def test_kimi_launch_proven_in_one_direction_keep_takeover(self):
        q = "Run this explicitly specified child probe."
        p = fixture("parent", ["Run an inspection."])
        child = fixture("child",[q,"my own request"], client="kimi_code",
                        dates=["2026-02-01T13:00:03Z","2026-02-01T13:01:30Z"])
        child["turns"][0]["usage"] = usage(17)
        step=finish_step(make_step("Bash", {"command": "cd /work && kimi -p '"+q+"'"},
                                   p["started_at"], "/work", "launcher"), "done", False)
        p["turns"][0]["steps"].append(step)
        unrelated = fixture("earlier",[q],client="kimi_code",dates=["2026-02-01T12:59:58Z"])
        rows,a = cleaned(unrelated,child,p)
        parent = next(s for s in rows if s["session_id"]=="parent")
        tail = next(s for s in rows if s["session_id"]=="child")
        self.assertEqual(tail["turns"][0]["user_text"], "my own request")
        self.assertEqual(len(rows),3)
        self.assertEqual(a["background_decisions"][0]["observed_child_tokens"],17)
        self.assertEqual(parent["turns"][0]["delegated_executions"][0]["usage_accounting"],"unreconciled")

    def test_repeated_client_local_id_has_distinct_event_locators(self):
        s = fixture("thread", ["first", "second"])
        for t in s["turns"]:
            t["user_message_id"] = "local-1"
        rows,_ = cleaned(s)
        self.assertEqual(len({t["event_id"] for t in rows[0]["turns"]}), 2)

    def test_verified_converted_replay_is_not_a_new_human_when_mapping_is_missing(self):
        original = fixture("source", ["a"], client="claude_code", source_sha256="abc")
        replay = fixture("converted", ["a", "conversion emitted an extra record"],
                         imported_from_id="source", import_source_sha256="abc")
        for t in replay["turns"]:
            t["is_imported_replay"] = True
        rows, audit = cleaned(original, replay)
        self.assertEqual([s["session_id"] for s in rows], ["source"])
        self.assertEqual(audit["dedup_decisions"][0]["unmapped_replay_count"], 1)

    def test_nonzero_cli_exit_can_still_identify_started_child(self):
        prompt = "transcribe this fully identifiable child prompt"
        sid = "8772fd84-16a3-489b-a4a0-794ac0be0edd"
        parent = fixture("parent", ["get transcript"])
        child = fixture(sid, [prompt], headless_exec=True)
        t = parent["turns"][0]
        t["steps"].append(finish_step(make_step("Bash", {"command": "codex exec '" + prompt + "'"},
                              t["timestamp"], "/work", "c"), "session ID: " + sid + " (model error)", True))
        rows, audit = cleaned(parent,child)
        self.assertEqual(len(rows), 1)
        self.assertEqual(audit["background_decisions"][0]["child_event_id"],
                         rows[0]["turns"][0]["delegated_executions"][0]["event_id"])

    def test_matching_suggestion_stays_a_human_and_preserves_only_possible_provenance(self):
        prompt = "Prepare a summary of these records"
        a = fixture("offer", ["suggest a follow-up"], client="claude_code")
        b = fixture("submitted", [prompt], client="claude_code", dates=["2026-02-01T14:00:00Z"])
        t = a["turns"][0]
        step = finish_step(make_step("spawn_task", {"prompt":prompt}, t["timestamp"], "/work", "card"),
                           "offered", False)
        step.update(human_start_offer=True, ended_at=t["timestamp"])
        t["steps"].append(step)
        rows,_ = cleaned(a,b)
        self.assertEqual(sum(s["human_turn_count"] for s in rows),2)
        new = next(s["turns"][0] for s in rows if s["session_id"]=="submitted")
        self.assertEqual(new["possible_text_sources"][0]["call_id"],"card")
        self.assertFalse(new["possible_text_sources"][0]["selection_observed"])
        self.assertEqual(branch_context(rows,"claude_code","submitted",new["event_id"])[0]["possible_text_sources"],
                         new["possible_text_sources"])
        b["workspace_path"]="/different"
        self.assertNotIn("possible_text_sources",cleaned(a,b)[0][1]["turns"][0])

    def test_mirror_order_and_conflicts(self):
        a=fixture("same",["u"],source_path="/store")
        a["turns"][0].update(user_message_id="m1",usage=usage(10))
        b=copy.deepcopy(a)
        b["turns"][0]["usage"]=usage(20)
        result=[]
        for inputs in ((a,b),(b,a)):
            rows,decisions = mirrors(copy.deepcopy(inputs))
            self.assertEqual(decisions[0]["conflicting_usage_snapshots"],1)
            result.append(rows)
        self.assertEqual(result[0],result[1])
        self.assertEqual(result[0][0]["turns"][0]["usage"]["total_tokens"],20)
