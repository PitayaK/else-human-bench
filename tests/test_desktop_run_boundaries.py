import tempfile
import unittest
from pathlib import Path

from metrics.run_steps import run_statistics
from parsers.desktop_sources import parse_indexed
from tests.test_desktop_sources import event, fake_store


class DesktopTaskBoundaries(unittest.TestCase):
    def _read(self, rows, origin):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / origin
            fake_store(folder, [(str(i), row) for i, row in enumerate(rows)])
            s, = parse_indexed([folder], {})
            return s

    def test_native_clock_names_input_but_shared_plan_does_not_identify_tool_run(self):
        for origin in ("cue_desktop_0.indexeddb.leveldb", "app_manus_0.indexeddb.leveldb"):
            with self.subTest(origin=origin):
                rows = []
                for i, user in enumerate(("one", "two")):
                    start = 1780000000000 + 10000*i
                    clock = {"taskId":user,"sessionId":"native","startedAt":start}
                    rows += [
                        event(user, ts=start, content="work"),
                        event("open"+user,"cascadeTaskClock",ts=start+1,clock={**clock,"phase":"open"}),
                        event("call"+user,"toolUsed",ts=start+2,actionId="op"+user,tool="execute",
                              planStepId="same-plan-node",status="success"),
                        event("close"+user,"cascadeTaskClock",ts=start+3,clock={**clock,"phase":"delivered"}),
                    ]
                s = self._read(rows, origin)
                self.assertTrue(s["run_step_requires_native_id"])
                self.assertEqual([t["native_turn_id"] for t in s["turns"]],["one","two"])
                self.assertEqual(s["turns"][0]["run_boundary"]["clock_event_id"],"openone")
                self.assertEqual(s["turns"][0]["steps"],[])
                self.assertEqual(len(s["unassigned_steps"]),2)
                self.assertNotIn("native_turn_id", s["unassigned_steps"][0])
                result = run_statistics([s])
                cov = result["coverage"]["overall"]
                self.assertEqual((cov["human_runs"], cov["steps_without_proven_run"]), (2,2))
                self.assertEqual(result["total"]["runs"],0)

    def test_scope_conflicting_clock_reuse_and_delivery_id_are_not_input_edges(self):
        start = 1780000000000
        rows = [event(r,ts=start,content="x") for r in ("alias","conflict","native","other")]
        for i, (task, sid, started, phase) in enumerate((
            ("unrelated","native",start,"open"), ("alias","native",start,"delivered"),
            ("native","native",start,"open"), ("other","different",start,"open"),
            ("conflict","native",start+1,"delivered"), ("conflict","native",start,"open"),
        )):
            rows.append(event("clock"+str(i),"cascadeTaskClock",ts=start+i+1,
                              clock=dict(taskId=task,sessionId=sid,startedAt=started,
                                         phase=phase,deliveryEventId="alias")))
        s = self._read(rows,"app_manus_0.indexeddb.leveldb")
        self.assertFalse(any(t.get("native_turn_id") for t in s["turns"]))

    def test_late_delivery_links_to_original_human_by_native_message_alias(self):
        start = 1780000000000
        clock = dict(sessionId="native",taskId="first",startedAt=start)
        s = self._read([
            event("first",ts=start,content="first request"),
            event("begin","cascadeTaskClock",ts=start+1,clock={**clock,"phase":"open"}),
            event("second",ts=start+2,content="new request"),
            event("tool","toolUsed",ts=start+3,actionId="action",tool="write",status="success"),
            event("progress",sender="assistant",ts=start+4,content="uncertain owner"),
            event("wrapper",sender="assistant",ts=start+5,content="first result",messageEventId="original"),
            event("end","cascadeTaskClock",ts=start+6,clock={**clock,"phase":"delivered","deliveryEventId":"original"}),
        ],"cue_desktop_0.indexeddb.leveldb")
        a,b = s["turns"]
        self.assertEqual(a["assistant_text"],"first result")
        self.assertEqual(a["messages"][0]["parent_id"],"first")
        self.assertEqual(a["messages"][0]["delivery_event_id"],"original")
        self.assertEqual(b["parent_status"],"unknown")
        self.assertEqual(b["assistant_text"],"")
        self.assertEqual([m["id"] for m in s["unassigned_messages"]],["progress"])
        self.assertEqual([x["call_id"] for x in s["unassigned_steps"]],["action"])

    def test_ambiguous_message_alias_and_competing_native_tasks_remain_unassigned(self):
        start = 1780000000000
        for competing in (True, False):
            with self.subTest(competing=competing):
                rows=[]
                for i,user in enumerate(("a","b")):
                    clock=dict(sessionId="native",startedAt=start+i,taskId=user)
                    rows.extend([event(user,ts=start+i,content=user),
                                 event("open"+user,"cascadeTaskClock",ts=start+i+1,clock={**clock,"phase":"open"}),
                                 event("end"+user,"cascadeTaskClock",ts=start+i+3,
                                       clock={**clock,"phase":"delivered","deliveryEventId":"reply" if competing or not i else "other"})])
                rows.append(event("one",sender="assistant",messageEventId="reply",content="visible",ts=start+5))
                if not competing:
                    rows.append(event("two",sender="assistant",messageEventId="reply",content="also visible",ts=start+6))
                s=self._read(rows,"app_manus_0.indexeddb.leveldb")
                self.assertFalse(any(t["assistant_text"] for t in s["turns"]))
                self.assertEqual(len(s["unassigned_messages"]),1 if competing else 2)

    def test_generic_linear_event_cache_retains_original_ordering(self):
        start = 1780000000000
        s=self._read([event("u",ts=start,content="q"),
                      event("r",ts=start+1,sender="assistant",content="a"),
                      event("tool","toolUsed",ts=start+2,actionId="id",tool="read",status="success")
                      ],"vendor_0.indexeddb.leveldb")
        self.assertEqual(s["turns"][0]["assistant_text"],"a")
        self.assertEqual(s["turns"][0]["steps"][0]["call_id"],"id")
        self.assertNotIn("unassigned_steps",s)
