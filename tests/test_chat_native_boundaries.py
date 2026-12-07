import unittest
from pathlib import Path

from metrics.run_steps import run_statistics
from parsers import claude_chat
from parsers._exports import chatgpt_sessions


def graph_node(mid, role, parent, run, *, recipient=None, hidden=False, sec=1):
    return {"id":mid,"parent":parent,"message":{"id":mid,"author":{"role":role},
            "create_time":1767225600+sec, "recipient":recipient,"content":{"parts":["data"]},
            "metadata":{"working_turn_id":run,"turn_exchange_id":run,
                        "is_visually_hidden_from_conversation":hidden}}}


def claude_message(mid, role, parent=None, blocks=None, stop=None):
    c = blocks if blocks is not None else [{"type":"text","text":"request"}]
    return {"uuid":mid,"sender":role,"parent_message_uuid":parent,"created_at":"2026-02-01T00:00:00Z",
            "truncated":False,"stop_reason":stop,"content":c}


class ChatNativeBoundaries(unittest.TestCase):
    def test_chatgpt_explicit_root_missing_parent_and_flat_unknown(self):
        root={"id":"root","parent":None,"message":None}
        user=graph_node("u","user","root","r")
        s,=chatgpt_sessions({"id":"s","mapping":{"root":root,"u":user}},Path("cache"),{})
        self.assertEqual(s["turns"][0]["parent_status"],"root")
        for node in [dict(user,parent="unavailable"),dict(user,parent=None,_missing_parent=True)]:
            s,=chatgpt_sessions({"id":"s","mapping":{"u":node}},Path("cache"),{})
            self.assertEqual(s["turns"][0]["parent_status"],"unknown")

    def test_claude_empty_tree_root_sentinel_and_real_missing_parent(self):
        sentinel=claude_chat.ROOT_UUID
        for parent,expected in ((sentinel,"root"),("missing","native_parent"),(None,"unknown")):
            s=claude_chat._session({"uuid":"s","chat_messages":[claude_message("u","human",parent)]},Path("cache"),{})
            self.assertEqual(s["turns"][0]["parent_status"],expected)
        s=claude_chat._session({"uuid":"s","chat_messages":[claude_message(sentinel,"assistant"),
                              claude_message("u","human",sentinel)]},Path("cache"),{})
        self.assertEqual(s["turns"][0]["parent_message_id"],sentinel)
        self.assertEqual(s["turns"][0]["parent_status"],"native_parent")

    def test_chatgpt_counts_only_verified_run_orphans(self):
        nodes = [graph_node("u","user",None,"r"), graph_node("normal","assistant","u","r",recipient="search"),
                 graph_node("orphan","assistant","missing","r",recipient="search"),
                 graph_node("receipt","tool","orphan","r",sec=2),
                 graph_node("only-declaration","assistant","missing","r",recipient="search"),
                 graph_node("synthetic","user","u","r",hidden=True),
                 graph_node("hidden-child","assistant","synthetic","r",recipient="search"),
                 graph_node("hidden-result","tool","hidden-child","r",sec=2)]
        session, = chatgpt_sessions({"conversation_id":"s","mapping":{n["id"]:n for n in nodes}},Path("cache"),{})
        result = run_statistics([session])
        self.assertEqual(result["total"]["runs"],1)
        self.assertEqual(result["total"]["individually_assigned_steps"],1)
        self.assertEqual(result["total"]["run_only_steps"],1)
        self.assertEqual([s["call_id"] for s in session["unassigned_steps"]],["orphan"])
        self.assertEqual(session["unassigned_steps"][0]["outcome"],"unknown")
        self.assertFalse(session["turns"][0]["assistant_text"])

    def test_chatgpt_conflicting_and_missing_turn_edges_are_not_inherited(self):
        nodes = [graph_node("u","user",None,"a"),graph_node("c","assistant","u","b",recipient="search"),
                 graph_node("x","assistant","u",None,recipient="search"),
                 graph_node("y","assistant","missing","a",recipient="search"),graph_node("returned","tool","y","b")]
        s, = chatgpt_sessions({"conversation_id":"s","mapping":{n["id"]:n for n in nodes}},Path("cache"),{})
        stats = run_statistics([s])
        self.assertEqual(stats["total"]["runs"],0)
        self.assertEqual(stats["coverage"]["overall"]["steps_with_conflicting_run_evidence"],1)
        self.assertEqual(stats["coverage"]["overall"]["steps_without_proven_run"],1)

    def test_claude_unique_terminal_response_with_contained_tools(self):
        blocks = [{"type":"tool_use","id":"c","name":"read","input":{},"start_timestamp":"2026-02-01T00:00:01Z"},
                  {"type":"tool_result","tool_use_id":"c","content":"result","is_error":False}]
        user,reply = claude_message("u","human"),claude_message("a","assistant","u",blocks,"end_turn")
        cases = [(True,[user,reply]), (False,[user,dict(reply,stop_reason="tool_use")]),
                 (False,[user,dict(reply,truncated=True)]), (False,[user,dict(reply,parent_message_uuid=None)]),
                 (False,[user,reply,dict(reply,uuid="alternative")]), (False,[user,reply,dict(reply,uuid="cont",parent_message_uuid="a")])]
        for eligible,messages in cases:
            with self.subTest(eligible=eligible,n=len(messages)):
                s=claude_chat._session(dict(uuid="s",chat_messages=messages),Path("cache"),{})
                metric=run_statistics([s])["total"]
                self.assertEqual(metric["runs"],int(eligible))
                if eligible:
                    t,=s["turns"]
                    self.assertEqual(t["native_turn_id"],"a")
                    self.assertEqual(t["steps"][0]["native_turn_id"],"a")
                    self.assertEqual(metric["observed_steps"],1)
