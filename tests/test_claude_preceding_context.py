import unittest
from pathlib import Path

from parsers.claude_code import _parse_file
from pipeline.context import branch_context
from tests.test_l1 import cleaned


def row(kind, uid, parent, second, text="", **extra):
    return dict(type=kind, uuid=uid, parentUuid=parent, timestamp=f"2026-06-01T00:00:{second:02d}Z",
                message={"role":kind,"content":text}, **extra)


def view(rows):
    s = _parse_file(Path("source.jsonl"), {}, {}, set(), records=rows)
    sessions, _ = cleaned(s)
    target = sessions[0]["turns"][-1]
    return sessions[0], branch_context(sessions, "claude_code", "source", target["event_id"])


class ClaudePrecedingContext(unittest.TestCase):
    def test_native_parent_arriving_out_of_order_can_restore_context_without_owning_tools(self):
        s,path = view([row("user","u",None,0,"start"), row("assistant","a","u",1,"attached"),
                       row("assistant","sibling","a",3,"alternative"),
                       row("assistant","detached","connector",3,"chosen"),
                       row("assistant","also-detached","detached",4,
                           [{"type":"tool_use","id":"check","name":"Read","input":{}}]),
                       row("system","connector","a",2), row("user","follow","also-detached",5,"yes")])
        self.assertEqual([x["user_message_id"] for x in path],["u","follow"])
        self.assertEqual(path[0]["assistant_text"],"attached")
        self.assertEqual([m["text"] for m in path[-1]["context_before_messages"] if m["text"]],["chosen"])
        self.assertNotIn("context_status",path[-1])
        self.assertEqual([t["steps"] for t in s["turns"]],[[],[]])
        self.assertEqual([step["call_id"] for step in s["unassigned_steps"]],["check"])
        self.assertEqual(s["human_turn_count"],2)

    def test_compaction_keeps_only_evidenced_post_boundary_context(self):
        _,path=view([row("user","u",None,0,"old"), row("system","comp",None,1,subtype="compact_boundary",
                       logicalParentUuid="u"),row("user","auto","comp",2,"machine summary",isCompactSummary=True),
                     row("assistant","new","auto",3,"post-compaction reply"),
                     row("user","q","new",4,"review")])
        self.assertEqual(len(path),1)
        self.assertEqual(path[0]["context_gap_reason"],"compaction_boundary")
        self.assertEqual([m["text"] for m in path[0]["context_before_messages"]],["post-compaction reply"])
        self.assertEqual(path[0]["user_text"],"review")

    def test_later_timestamp_never_enters_recovered_visible_prefix(self):
        _,path=view([row("user","u",None,0,"old"),row("assistant","new","link",10,"late delivery"),
                     row("user","q","new",6,"review"),row("system","link","u",5)])
        self.assertEqual(len(path),2)
        self.assertEqual(path[-1]["context_before_messages"],[])

    def test_known_native_controls_link_context_without_exposing_control_text(self):
        for marker,fields in [("hidden",{"isMeta":True}), ("<task-notification>private</task-notification>",
                {"origin":{"kind":"task-notification"}}), ("[Request interrupted by user]",{}),
                ("<local-command-stdout>private</local-command-stdout>",{})]:
            with self.subTest(marker=marker):
                _,path=view([row("user","u",None,0,"start"),row("assistant","detached","meta",3,"known reply"),
                             row("user","meta","u",2,marker,**fields),row("user","q","detached",4,"review")])
                self.assertEqual([k["user_message_id"] for k in path],["u","q"])
                self.assertEqual([m["text"] for m in path[-1]["context_before_messages"]],["known reply"])

    def test_input_of_unknown_origin_without_a_native_submission_is_a_gap(self):
        _,path=view([row("user","u",None,0,"start"),row("assistant","detached","missing",3,"known reply"),
                     row("user","missing","u",2,"unattributed",origin={"kind":"unknown"}),
                     row("user","q","detached",4,"review")])
        self.assertEqual(len(path),1)
        self.assertEqual(path[0]["context_gap_reason"],"unobserved_input_boundary")
