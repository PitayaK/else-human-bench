import json
import tempfile
import unittest
from pathlib import Path

from parsers import kimi_code

TS=1795000000

def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(map(json.dumps, rows))+"\n")

def payload(seq,kind,**values):
    event={"type":kind,"time":TS+seq,"agentId":"main",**values}
    return {"kind":"event","seq":seq,"envelope":{"session_id":"session_x","epoch":"epoch1",
            "type":kind,"timestamp":"2026-11-18T12:00:00Z","payload":event}}


class KimiAlternate(unittest.TestCase):
    def event_rows(self):
        return [
            {"kind":"journal_header","version":1,"epoch":"epoch1","created_at":TS},
            payload(1,"turn.started",prompt="do it",origin={"kind":"user"},promptId="pid"),
            payload(2,"tool.call.started",name="Write",args={"path":"/work/a.md"},toolCallId="call"),
            payload(3,"tool.result",output="okay",toolCallId="call"),
            payload(4,"turn.step.completed",stepId="st",usage={"inputOther":1,"inputCacheRead":2,"inputCacheCreation":0,"output":3}),
            payload(5,"event.question.requested",question_id="question"),
            payload(6,"event.question.answered",question_id="question",answers={"Choose":"B"}),
            payload(7,"turn.ended"),
        ]

    def test_server_only_and_history_only_commands(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d);p=home/".kimi-code/server/events/renamed.jsonl"
            write(p,self.event_rows())
            write(home/".kimi-code/user-history/history.jsonl",[{"content":"/model"},{"content":"do it"},{"content":"undelivered"}])
            self.assertTrue(kimi_code.matches_discovered(p,p.read_bytes()))
            a={}
            session,=kimi_code.parse(home,a)
            self.assertEqual(session["session_id"],"session_x")
            self.assertEqual([t["user_text"] for t in session["turns"]],["do it","B"])
            self.assertEqual(session["turns"][0]["steps"][0]["outcome"],"success")
            self.assertEqual(session["turns"][0]["usage"]["total_tokens"],6)
            self.assertEqual(a["input_history_matching_turn_text"],1)
            self.assertEqual(a["input_history_unlinked_slash_entries"],1)
            self.assertEqual(a["input_history_without_delivery_evidence"],1)

    def test_transport_mirror_and_question_ownership(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d);p=home/".kimi-code/server/events/session_x.jsonl"
            write(p,self.event_rows())
            wire=home/".kimi-code/sessions/w/session_x/agents/main/wire.jsonl"
            write(wire,[
                {"type":"turn.prompt","time":TS+1,"input":"do it","origin":{"kind":"user"},"promptId":"pid"},
                {"type":"interaction.request","time":TS+5,"id":"question","kind":"question"},
                {"type":"interaction.resolved","time":TS+6,"id":"question","response":{"answers":{"Choose":"B"}}},
                {"type":"interaction.resolved","time":TS+7,"id":"question","response":{"answers":{"Choose":"B"}}}])
            a={};s,=kimi_code.parse(home,a)
            self.assertEqual([t["user_text"] for t in s["turns"]],["do it","B"])
            self.assertEqual(a["structured_human_answers"],1)
            self.assertEqual(s["turns"][0]["steps"][0]["call_id"], "call")
            self.assertEqual(a["server_only_tool_calls"],1)
            self.assertEqual(s["turns"][0]["usage"]["total_tokens"],6)
            self.assertEqual(a["server_turns_matching_wire"],2)
            self.assertNotIn("additional_server_human_turns",a)
