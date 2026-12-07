import unittest

from metrics.run_steps import run_statistics


def step(call_id, run=None, **fields):
    return {"tool_name":"exec_command", "call_id":call_id, "native_turn_id":run, **fields}


def turn(event_id, run=None, steps=(), **fields):
    return {"event_id":event_id, "native_turn_id":run, "steps":list(steps),
            "tool_history_status":"complete", **fields}


def session(client, sid, turns, loose=(), **fields):
    return {"client":client, "session_id":sid, "turns":turns, "unassigned_steps":list(loose), **fields}


class NativeRunSteps(unittest.TestCase):
    def test_receipt_scoped_adapter_keeps_missing_conflicting_and_foreign_run_edges_out(self):
        s = session("claude_code","s",[turn("human","prompt",[
            step("confirmed","prompt"), step("unconfirmed"),
            step("conflict","prompt",run_boundary_conflict=True),
            step("fork","prompt",counting_only_branch="ancestor",native_run_source_session_id="branch")
        ])],run_step_requires_native_id=True)
        result = run_statistics([s])
        self.assertEqual(result["total"]["observed_steps"],1)
        self.assertEqual(result["coverage"]["overall"]["steps_without_proven_run"],2)
        self.assertEqual(result["coverage"]["overall"]["steps_with_conflicting_run_evidence"],1)

    def test_exact_steps_include_zero_and_keep_partial_and_unknown_separate(self):
        transcript = session("codex","s",
            [turn("a","one",[step("1"),step("2")]),
             turn("b","two",[step("3")],tool_history_status="partial"),
             turn("c","two",tool_history_status="partial"),
             turn("d","two",tool_history_status="partial"),
             turn("e","no-action",[step("control",tool_name="wait")]),
             turn("f","unobserved",tool_history_status="partial")],
            [step("4","two"), step("5","two",outcome="error"), step("6","machine"),
             step("injected","two",is_system_injected=True)])
        no_boundary = session("codex","other",[turn("g",None,[step("no-identifier")])])
        result = run_statistics([transcript, no_boundary])
        total = result["total"]
        self.assertEqual((total["runs"],total["human_inputs"],total["observed_steps"]),(3,5,5))
        self.assertNotIn("mean_observed_steps_per_input", total)
        self.assertEqual(total["confirmed_zero"], {"runs":1,"human_inputs":1})
        self.assertEqual(total["unknown"], {"runs":1,"human_inputs":1})
        self.assertEqual(total["positive_lower_bound"], {"runs":1,"human_inputs":3,"observed_steps":3})
        exact = total["exact"]
        self.assertEqual((exact["runs"],exact["human_inputs"],exact["observed_steps"]),(2,2,2))
        self.assertEqual(exact["mean_observed_steps_per_input"],1)
        self.assertEqual(exact["median_observed_steps_per_run"],1)
        self.assertEqual((exact["p90_observed_steps_per_run"],exact["max_observed_steps_per_run"]),(2,2))
        self.assertEqual((total["individually_assigned_steps"],total["run_only_steps"]),(3,2))
        coverage = result["coverage"]["overall"]
        self.assertEqual(coverage["steps_without_proven_run"],1)
        self.assertEqual(coverage["steps_without_retained_human_in_run"],1)
        self.assertEqual(coverage["inputs_without_proven_run"],1)
        self.assertEqual(coverage["human_runs_without_observed_execution"],2)
        self.assertEqual(coverage["included_runs_with_partial_input_history"],1)
        self.assertEqual(coverage["excluded_control_or_injected_records"],2)
        two = next(r for r in result["runs"] if r["run_id"]=="two")
        self.assertEqual([t["event_id"] for t in two["human_turns"]],["b","c","d"])

    def test_deduplicate_within_session_only_and_quarantine_conflicts(self):
        a = session("codex","a",[turn("human-a",0,[step("same"),step("reused"),step("disagrees",1)])],
                    [step("same",0),step("reused",2)])
        b = session("codex","b",[turn("human-b","0",[step("same")])])
        c = session("other","a",[turn("human-c",steps=[step("same")],run_boundary={"id":"0","basis":"native_start"})])
        result = run_statistics([a,b,c])
        self.assertEqual((result["total"]["runs"],result["total"]["observed_steps"]),(3,3))
        self.assertEqual(result["by_client"]["codex"]["observed_steps"],2)
        self.assertEqual(result["coverage"]["overall"]["duplicate_execution_records"],2)
        self.assertEqual(result["coverage"]["overall"]["steps_with_conflicting_run_evidence"],2)

    def test_older_inputs_with_unknown_run_are_separate_from_observed_zero(self):
        s=session("unknown","x",[turn("x",steps=[step("s",tool_name="read")])],[step("orphan")])
        out=run_statistics([s])
        self.assertEqual(out["total"]["runs"],0)
        self.assertIsNone(out["total"]["exact"]["mean_observed_steps_per_input"])
        self.assertIsNone(out["by_client"]["unknown"]["exact"]["median_observed_steps_per_run"])
        self.assertEqual(out["coverage"]["by_client"]["unknown"]["steps_without_proven_run"],2)
        self.assertEqual(out["coverage"]["by_client"]["unknown"]["human_runs_without_observed_execution"],0)

    def test_clipped_input_sets_are_not_full_run_denominators(self):
        s=session("codex","s",[turn("x","r",[step("c","r")]),turn("y","ok",[step("d")])],
                  [step("group","r")],window_partial_native_runs=["r"])
        r=run_statistics([s])
        self.assertEqual((r["total"]["runs"],r["total"]["observed_steps"]),(1,1))
        self.assertEqual(r["coverage"]["overall"]["steps_in_window_partial_runs"],2)
        self.assertEqual(r["coverage"]["overall"]["inputs_in_window_partial_runs"],1)

    def test_an_unmapped_fork_step_does_not_lose_the_owner_of_its_sibling(self):
        s=session("codex","s",[turn("x","r",[step("fork",counting_only_branch="other"),step("own")])])
        r=run_statistics([s])
        self.assertEqual(r["total"]["individually_assigned_steps"],1)
        self.assertEqual(r["coverage"]["overall"]["steps_without_proven_run"],1)

    def test_branch_calls_need_compatible_session_and_run_ids(self):
        local = step("same","r")
        foreign = step("same","r",counting_only_branch="fork-row",native_run_source_session_id="fork")
        unknown = step("same","r",counting_only_branch="unscoped-fork-row")
        s=session("codex","s",[turn("x","r",[local,foreign,unknown])])
        result=run_statistics([s])
        self.assertEqual(result["total"]["exact"]["runs"],0)
        self.assertEqual(result["total"]["positive_lower_bound"]["observed_steps"],1)
        self.assertEqual(result["coverage"]["overall"]["duplicate_execution_records"],0)
        self.assertEqual(result["coverage"]["overall"]["steps_without_proven_run"],2)

    def test_incomplete_run_after_dedup_has_separate_disjoint_accounting(self):
        s=session("codex","s",[turn("x","r",[step("cut")]),turn("y","both",[step("w")])],
                  dedup_partial_native_runs=["r","both"],window_partial_native_runs=["both"])
        result=run_statistics([s])
        self.assertEqual(result["total"]["exact"]["runs"],0)
        cov=result["coverage"]["overall"]
        for reason in ("window_partial_runs","dedup_partial_runs"):
            self.assertEqual((cov[reason],cov["inputs_in_"+reason],cov["steps_in_"+reason]),(1,1,1))

    def test_unbounded_steps_or_inputs_prevent_confirming_zero_or_an_exact_positive(self):
        turns = [turn("x","r"), turn("y","s",[step("a","s")])]
        for source in (session("client","s",turns,[step("orphan")]),
                       session("client","s",turns,window_unplaced_steps=[step("clipped-orphan")]),
                       session("client","s",[*turns, turn("orphan",None)])):
            result = run_statistics([source])
            states = {row["run_id"]:(row["step_count_status"],row["step_count"]) for row in result["runs"]}
            self.assertEqual(states, {"r":("unknown",None),"s":("positive_lower_bound",None)})
            self.assertEqual(result["total"]["confirmed_zero"]["runs"],0)
            self.assertEqual(result["total"]["exact"]["runs"],0)

    def test_conflicting_candidate_runs_do_not_contaminate_independent_scope(self):
        source = session("client","s",[turn("x","a",[step("mismatch","b")]),turn("y","b"),turn("z","c")])
        summary = run_statistics([source])["total"]
        self.assertEqual(summary["unknown"]["runs"],2)
        self.assertEqual(summary["confirmed_zero"]["runs"],1)
        loose = step("reused",run_boundary_conflict=True,candidate_native_turn_ids=["a","b"])
        source = session("client","s",[turn("x","a"),turn("y","b"),turn("z","c")],[loose])
        result = run_statistics([source])
        self.assertEqual(result["total"]["unknown"]["runs"],2)
        self.assertEqual(result["total"]["confirmed_zero"]["runs"],1)
        self.assertEqual(result["coverage"]["overall"]["steps_with_conflicting_run_evidence"],1)

    def test_native_run_history_can_confirm_steps_shared_by_multiple_inputs(self):
        shared = {"tool_history_status":"partial", "run_tool_history_status":"complete"}
        inputs = [turn("u1","r",**shared), turn("u2","r",**shared)]
        calls = [step("call1","r"), step("call2","r")]
        result = run_statistics([session("codex","s",inputs,calls)])
        exact = result["total"]["exact"]
        self.assertEqual((exact["runs"],exact["human_inputs"],exact["run_only_steps"]),(1,2,2))
        self.assertEqual((exact["mean_observed_steps_per_input"],exact["median_observed_steps_per_run"]),(1,2))
        row, = result["runs"]
        self.assertEqual((row["step_history_basis"],row["inputs_without_complete_step_history"]),
                         ("complete_native_run",2))
        for source in (session("codex","s",inputs,calls+[step("unplaced")]),
                       session("codex","s",inputs,calls,window_partial_native_runs=["r"])):
            self.assertEqual(run_statistics([source])["total"]["exact"]["runs"],0)

    def test_native_run_history_requires_agreement_across_all_retained_inputs(self):
        for other in (None,"partial","unknown"):
            source = session("codex","s",[turn("u1","r",run_tool_history_status="complete"),
                                          turn("u2","r",run_tool_history_status=other)], [step("call","r")])
            result = run_statistics([source])
            self.assertEqual(result["total"]["positive_lower_bound"]["observed_steps"],1)
            self.assertEqual(result["total"]["exact"]["runs"],0)

    def test_poll_excludes_only_documented_empty_terminal_input(self):
        poll = step("poll",tool_name="functions.write_stdin",arguments={"chars":""})
        newline = step("input",tool_name="functions.write_stdin",arguments={"chars":"\n"})
        unavailable = step("old",tool_name="write_stdin")
        source = session("codex","s",[turn("one","a",[poll]),turn("two","b",[newline,unavailable])])
        result = run_statistics([source])
        self.assertEqual(result["total"]["exact"]["observed_steps"],2)
        self.assertEqual(result["total"]["confirmed_zero"]["runs"],1)
        self.assertEqual(result["coverage"]["overall"]["excluded_control_or_injected_records"],1)


if __name__ == "__main__":
    unittest.main()
