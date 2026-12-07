import copy
import unittest
from datetime import datetime, timezone
from pathlib import Path

from parsers.common import make_step, make_turn, finish_step, usage
from pipeline.l1_clean import clean


def fixture(sid, texts, client="codex", dates=None, **fields):
    dates = dates or [f"2026-02-01T13:{n:02d}:00+00:00" for n in range(len(texts))]
    turns = [make_turn(ts, body) for ts, body in zip(dates, texts)]
    return dict(client=client, session_id=sid, workspace_path="/work", started_at=dates[0],
                ended_at=dates[-1], turns=turns, **fields)


def cleaned(*sessions):
    return clean(copy.deepcopy(sessions), home=Path("/home/test"), since=datetime(2026,1,1,tzinfo=timezone.utc))


class Cleaning(unittest.TestCase):
    def test_window_cannot_reduce_the_input_denominator_of_a_native_run(self):
        s = fixture("same-run", ["first","second"],
                    dates=["2025-12-31T23:59:00Z","2026-01-01T00:01:00Z"])
        for t in s["turns"]:
            t["native_turn_id"] = "native-run"
        rows, _ = cleaned(s)
        self.assertEqual(rows[0]["window_partial_native_runs"], ["native-run"])
        self.assertEqual(rows[0]["human_turn_count"], 1)

    def test_declared_protocol_boundary_is_clipped_like_a_native_turn_id(self):
        s = fixture("derived", ["first","second"],
                    dates=["2025-12-31T23:59:00Z","2026-01-01T00:01:00Z"])
        for t in s["turns"]:
            t["run_boundary"] = {"id":"group","basis":"native_answer_lifecycle"}
        rows, _ = cleaned(s)
        self.assertEqual(rows[0]["window_partial_native_runs"],["group"])

    def test_fork_dedup_and_time_window_both_preserve_partial_run_evidence(self):
        dates = ["2025-12-30T00:00:00Z", "2025-12-31T00:00:00Z",
                 "2026-02-01T00:00:00Z", "2026-02-01T00:01:00Z"]
        original = fixture("parent", ["shared first"], dates=dates[:1])
        fork = fixture("child", ["shared first", "earlier", "continue", "later"], dates=dates,
                       forked_from_id="parent")
        for t, run in zip(fork["turns"], ("common", "cross-date", "common", "cross-date")):
            t["run_boundary"] = {"id":run, "basis":"native_lifecycle"}
        rows, _ = cleaned(original, fork)
        self.assertEqual(len(rows), 1)
        kept = rows[0]
        self.assertEqual(kept["dedup_partial_native_runs"], ["common"])
        self.assertEqual(kept["window_partial_native_runs"], ["cross-date"])
        self.assertEqual(kept["human_turn_count"], 2)

    def test_single_turn_boundaries(self):
        samples = []
        for sid, count, write, fail in (("qa",0,False,False),("two",2,False,False),
                                      ("three",3,False,False),("write",1,True,False),("error",1,True,True)):
            s = fixture(sid,[sid])
            t = s["turns"][0]
            for i in range(count):
                step = make_step("Write" if write else "Read", {"file_path":"file.md"}, t["timestamp"], "/work")
                t["steps"].append(finish_step(step, "", fail))
            samples.append(s)
        result, _ = cleaned(*samples)
        self.assertEqual({s["session_id"] for s in result}, {"qa","two","three","write","error"})
        self.assertEqual({s["session_id"] for s in result if s["has_substantive_execution"]}, {"three","write"})

    def test_registry_dedup_keeps_independent_continuation_and_unavailable_source(self):
        s = fixture("source",["原始"],client="claude_code",source_sha256="abc")
        replay = fixture("replay",["transformed","new"],imported_from_id="source",import_source_sha256="abc")
        replay["turns"][0]["is_imported_replay"] = True
        replay["turns"][1]["is_imported_replay"] = False
        kept, audit = cleaned(replay,s)
        self.assertEqual([(x["session_id"],len(x["turns"])) for x in kept], [("source",1),("replay",1)])
        self.assertEqual(audit["dedup_decisions"][0]["evidence"], {"registered_import_verified_source":1})
        orphan, _ = cleaned(replay)
        self.assertEqual(orphan[0]["human_turn_count"],2)

    def test_truncated_source_never_drops_unmatched_import(self):
        s = fixture("source",["first"],client="claude_code",source_sha256="changed")
        replay = fixture("replay",["first","unique"],imported_from_id="source",import_source_sha256="old")
        for t in replay["turns"]:
            t["is_imported_replay"]=True
        result,_ = cleaned(s,replay)
        self.assertEqual({t["user_text"] for x in result for t in x["turns"]},{"first","unique"})

    def test_shared_prefix_fork_usage_owned_once(self):
        s = fixture("original",["first","next"],client="claude_code")
        fork = fixture("branch",["first","new work"],client="claude_code",forked_from_id="original")
        uid = "279299e2-08d2-4490-871e-e291e45691ce"
        for x in (s,fork):
            x["turns"][0].update(user_message_id=uid,usage_by_message={"m1":usage(10)})
            x["unattributed_usage_by_message"]={"m1":usage(10)}
        fork["turns"][0]["usage_by_message"]["m2"] = usage(2)
        fork["turns"][1]["usage_by_message"] = {"m2":usage(2),"m3":usage(3)}
        result,audit = cleaned(fork,s)
        self.assertEqual(sum(x["human_turn_count"] for x in result),3)
        self.assertEqual(sum(t["usage"]["total_tokens"] for x in result for t in x["turns"]),15)
        self.assertEqual(audit["claude_usage_ids_owned"],3)

    def test_same_ordinal_separate_prompts_and_common_greetings_survive(self):
        a,b,c = fixture("a",["hi"]),fixture("b",["hi"]),fixture("c",["different"])
        for s in (a,c):
            s["turns"][0]["user_message_id"]="item-1"
        self.assertEqual(len(cleaned(a,b,c)[0]),3)

    def test_independent_runs_reuse_prompts_but_produce_different_results(self):
        texts = ["repeat this experiment", "inspect the result", "summarize"]
        a = fixture("left", texts)
        b = fixture("right", texts, dates=[f"2026-02-01T13:{n+2:02d}:00+00:00" for n in range(3)])
        for i in range(3):
            a["turns"][i]["assistant_text"] = "first independent result" * 2
            b["turns"][i]["assistant_text"] = "second independent result" * 2
        self.assertEqual([s["human_turn_count"] for s in cleaned(a,b)[0]], [3,3])

    def test_explicit_nested_forks_preserve_new_human_interactions(self):
        a = fixture("root",["hi"])
        b = fixture("fork-one",["hi","next"],forked_from_id="root")
        c = fixture("fork-two",["hi","next","last"],forked_from_id="fork-one")
        result,_ = cleaned(c,b,a)
        self.assertEqual(sorted(t["user_text"] for s in result for t in s["turns"]),["hi","last","next"])

    def test_headless_user_instruction_survives_proven_automation_does_not(self):
        prompt = "do this independently identifiable scripted check"
        machine = fixture("machine",[prompt],headless_exec=True)
        human = fixture("human",["write my report"],headless_exec=True)
        heartbeat = fixture("tick",["Use the terminal tool to run sleep 75. After it finishes, reply only OK."],headless_exec=True)
        parent = fixture("parent",["run the check"])
        t = parent["turns"][0]
        t["steps"].append(finish_step(make_step("exec_command", {"cmd": "codex exec '"+prompt+"'"},
                                                t["timestamp"], "/project"), "ok"))
        rows,audit = cleaned(machine,human,heartbeat,parent)
        self.assertEqual({s["session_id"] for s in rows}, {"human","parent"})
        self.assertEqual({d["reason"] for d in audit["background_decisions"]},
                         {"scripted_heartbeat","parent_agent_exec_invocation"})

    def test_coordination_only_multiturn_still_enters_human_denominator(self):
        s = fixture("planning",["let us plan","agreed"])
        t = s["turns"][0]
        t["steps"].append(finish_step(make_step("functions.update_plan",{},t["timestamp"],"/work"),"ok"))
        rows,_ = cleaned(s)
        self.assertEqual(rows[0]["human_turn_count"],2)
        self.assertFalse(rows[0]["has_substantive_execution"])

    def test_closed_lower_open_upper_bound_and_no_whole_session_charge(self):
        s = fixture("boundary",["before","inside","at end"],dates=[
            "2025-12-31T15:59:00+00:00","2025-12-31T16:00:00+00:00","2026-01-01T16:00:00+00:00"])
        s["unallocated_usage"]=usage(total_tokens=200,is_exact_split=False)
        rows,audit=clean([s],home="/user",since=datetime.fromisoformat("2026-01-01T00:00:00+08:00"),
                         until=datetime.fromisoformat("2026-01-02T00:00:00+08:00"))
        self.assertEqual([t["user_text"] for t in rows[0]["turns"]],["inside"])
        self.assertNotIn("unallocated_usage",rows[0])
        self.assertEqual(audit["unallocatable_window_tokens"],200)
