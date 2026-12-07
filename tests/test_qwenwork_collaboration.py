import copy
import json
import tempfile
import unittest
from pathlib import Path

from parsers._qwen_work_collaboration import sessions


def acp(*events):
    return "".join(json.dumps({"jsonrpc":"2.0", **event}) + "\n" for event in events)


def update(kind, text):
    return {"method":"session/update", "params":{"sessionId":"acp-session", "update":{
        "sessionUpdate":kind, "content":{"type":"text", "text":text}}}}


def state():
    return {"version":1, "accounts":{"local":{"accountId":"local", "userId":"human", "orgId":"team",
        "messages":{
            "p":{"messageId":"p", "conversationId":"room", "sender":{"id":"human","type":"HUMAN"},
                 "text":"My question", "createdAt":{"seconds":"1780000000", "nanos":123456789}},
            "r":{"messageId":"r", "conversationId":"room", "replyToMessageId":"p",
                 "sender":{"id":"assistant","type":"DE"}, "cardRef":{"cardId":"card"}},
        },
        "cards":{"card":{"cardId":"card", "partial":False, "resourceState":"AVAILABLE",
            "contentStatus":"CARD_CONTENT_STATUS_FINAL", "contentFormat":"CARD_CONTENT_FORMAT_ACP_NDJSON_V1",
            "messageLink":{"cid":"room", "messageId":"r"},
            "terminalAt":{"seconds":"1780000002", "nanos":123456789},
            "content":acp({"method":"session/prompt","params":{"sessionId":"acp-session"}},
                          update("agent_thought_chunk","hidden"), update("agent_message_chunk","seen"),
                          {"id":"acp-request","result":{"stopReason":"end_turn"}})}}}}}


def decode(obj):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)/"state.json"
        p.write_text(json.dumps(obj))
        return list(sessions(p, {}))


class CollaborationState(unittest.TestCase):
    def test_projection_only_and_stable_account_scope(self):
        original = state()
        row,=decode(original)
        t,=row["turns"]
        self.assertEqual((row["client"],t["user_text"],t["assistant_text"]),("qwen_work","My question","seen"))
        self.assertEqual((t["duration_sec"],t["steps"],t["usage"]["is_observed"],row["tools_observed"]),
                         (2,[],False,False))
        self.assertEqual(t["collaboration_acp_session_ids"], ["acp-session"])
        alternate=copy.deepcopy(original)
        alternate["accounts"]["different"]=alternate["accounts"].pop("local")
        self.assertNotEqual(decode(alternate)[0]["session_id"],row["session_id"])

    def test_partial_removed_blocked_ambiguous_or_other_author(self):
        for invalid in ("removed","denied","tombstone","partial","blocked","foreign","link","another_session","pending","split"):
            with self.subTest(invalid=invalid):
                obj=state()
                a=obj["accounts"]["local"]
                c=a["cards"]["card"]
                if invalid=="removed":
                    a["removedMessages"]={"p":{"revision":3}}
                elif invalid=="denied":
                    a["attention"]={"denied":{'["room",""]':{}}}
                elif invalid=="tombstone":
                    a["removedConversations"]={"room":{"revision":1}}
                elif invalid=="partial":
                    c["partial"]=True
                elif invalid=="blocked":
                    c["content"]+=acp({"method":"session/update","params":{"update":{"_meta":{"content_blocked":True}}}})
                elif invalid=="foreign":
                    a["messages"]["p"]["sender"]["id"]="other-person"
                elif invalid=="link":
                    c["messageLink"]["messageId"]="other"
                elif invalid=="another_session":
                    c["content"]+=acp({"method":"session/update","params":{"sessionId":"unrelated"}})
                elif invalid=="pending":
                    c["contentStatus"]="STREAMING"
                else:
                    c["content"]+=acp({"method":"session/prompt","params":{"sessionId":"acp-session"}})
                self.assertEqual(decode(obj),[])

    def test_two_agents_one_human_and_dropped_clock(self):
        obj=state(); a=obj["accounts"]["local"]; cards=a["cards"]; messages=a["messages"]
        messages["r2"]=dict(messages["r"],messageId="r2",cardRef={"cardId":"legacy"})
        cards["legacy"] = {"cardId":"legacy","resourceState":"AVAILABLE","contentStatus":"FINAL",
                           "contentFormat":"CARD_CONTENT_FORMAT_UNSPECIFIED","markdown":"a second answer"}
        messages["p"].pop("createdAt")
        result,=decode(obj)
        t,=result["turns"]
        self.assertEqual(result["time_status"],"undated")
        self.assertEqual(t["assistant_text"],"seen\na second answer")
        self.assertIsNone(t["duration_sec"])
