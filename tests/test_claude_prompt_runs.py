"""Regression tests for Claude Code's prompt grouping and native tool receipts."""
from pathlib import Path
import unittest

from parsers.claude_code import _parse_file


def user(uid, prompt, text="work", **fields):
    return dict(type="user", uuid=uid, sessionId="native", promptId=prompt, message={"content":text}, **fields)


def call(uid, parent, cid, request="request", message="message"):
    return dict(type="assistant", uuid=uid, parentUuid=parent, requestId=request, sessionId="native",
                message={"id":message,"content":[{"type":"tool_use","id":cid,"name":"Read","input":{}}]})


def receipt(uid, parent, cid, prompt, call_uid):
    return user(uid,prompt,[{"type":"tool_result","tool_use_id":cid,"content":"done"}],
                parentUuid=parent,sourceToolAssistantUUID=call_uid)


def parse(rows):
    records=[dict(row,timestamp=f"2026-01-01T00:00:{i:02d}Z") for i,row in enumerate(rows)]
    return _parse_file(Path("native.jsonl"),{}, {}, set(),records=records)


class ClaudePromptRuns(unittest.TestCase):
    def test_prompt_groups_submissions_distinct_from_api_requests(self):
        result=parse([user("u","p"),call("a","u","x","api-1","m1"),receipt("r","a","x","p","a"),
                      user("v","p","follow",parentUuid="r"),call("b","v","y","api-2","m2"),
                      receipt("s","b","y","p","b"),call("c","s","pending","api-3","m3")])
        self.assertTrue(result["run_step_requires_native_id"])
        self.assertEqual([t["native_turn_id"] for t in result["turns"]],["p","p"])
        x,y,pending=[s for t in result["turns"] for s in t["steps"]]
        self.assertEqual((x["native_turn_id"],y["native_turn_id"]),("p","p"))
        self.assertEqual(y["native_run_source_session_id"],"native")
        self.assertEqual(y["run_boundary"]["source_tool_assistant_uuid"],"b")
        self.assertNotIn("native_turn_id",pending)

    def test_late_receipt_and_unknown_owner(self):
        s=parse([user("u","first"),call("a","u","x"),user("v","second",parentUuid="a"),
                 receipt("r","a","x","first","a"),call("orphan","absent","z"),
                 receipt("q","orphan","z","second","orphan")])
        self.assertEqual(s["turns"][0]["steps"][0]["native_turn_id"],"first")
        orphan,=s["unassigned_steps"]
        self.assertEqual(orphan["native_turn_id"],"second")
        self.assertFalse(orphan.get("run_boundary_conflict"))

    def test_conflicting_native_evidence_stays_separate(self):
        s=parse([user("u","p"),call("a","u","x"),receipt("r","a","x","p","a"),
                 receipt("s","a","x","other","a"),call("b","u","y"),
                 receipt("t","b","y","p","unrelated"),call("c","u","z"),receipt("v","c","z","other","c")])
        x,y,z=s["turns"][0]["steps"]
        self.assertTrue(all(step["run_boundary_conflict"] for step in (x,y,z)))
        self.assertNotIn("native_turn_id",x)
        self.assertNotIn("native_turn_id",y)
        self.assertEqual(z["native_turn_id"],"other")

    def test_request_id_only_does_not_imply_a_native_prompt(self):
        s=parse([user("u",None),call("a","u","x"),receipt("r","a","x",None,"a")])
        t,=s["turns"]
        self.assertNotIn("native_turn_id",t)
        self.assertNotIn("native_turn_id",t["steps"][0])

    def test_duplicate_stream_views_are_one_declaration(self):
        s=parse([user("u","p"),call("a","u","x"),call("a2","u","x"),
                 receipt("r","a2","x","p","a2")])
        step,=s["turns"][0]["steps"]
        self.assertFalse(step.get("run_boundary_conflict"))
        self.assertEqual(step["native_turn_id"],"p")
