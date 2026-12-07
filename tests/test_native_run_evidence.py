import io
import json
import tempfile
import unittest
from pathlib import Path

from parsers import codex, copilot_cli, deepseek_dsh, kimi_code


def when(second):
    return f"2026-05-02T00:00:{second:02d}.000000+00:00"


def record(event_type, second, **fields):
    return dict(type=event_type, time=when(second), **fields)


class NativeRunEvidence(unittest.TestCase):
    def test_codex_ambiguous_step_keeps_native_run_and_never_uses_latest_input(self):
        conv = codex._Conversation("/work", "model")
        native = "native-run"
        conv.ingest(dict(type="turn_context",timestamp=when(0),payload={"turn_id":native,"approval_policy":"never"}))
        for i in (1,2):
            conv.item(dict(type="userMessage",id=f"user-{i}",content=[dict(type="input_text",text=f"work {i}")]),
                      when(i),None,native)
            conv.response(dict(type="function_call",name="read_file",call_id=f"tool-{i}",arguments={}),when(i))
        conv.ingest(dict(type="event_msg",timestamp=when(3),payload=dict(type="task_complete",turn_id=native)))
        a,b = conv.build()
        self.assertEqual(a["steps"][0]["native_turn_id"],native)
        self.assertEqual(conv.unassigned_steps[0]["native_turn_id"],native)
        self.assertFalse(b["steps"])
        self.assertNotEqual(b.get("autonomy_boundary_status"),"complete")

    def test_codex_native_permission_keeps_unknown_actor_and_unresolved_gate(self):
        conv = codex._Conversation("/work",None)
        n = "run"
        conv.ingest(dict(type="turn_context",timestamp=when(0),payload={"turn_id":n,"approval_policy":"on-request"}))
        conv.item(dict(type="userMessage",id="u",content=[dict(type="input_text",text="start")]),when(1),None,n)
        def control(k, at, cid, **kw):
            conv.ingest(dict(type="event_msg", timestamp=when(at), payload=dict(type=k,turn_id=n,call_id=cid,**kw)))
        control("exec_approval_request",2,"a")
        control("exec_approval_response",3,"a",decision="approved")
        control("exec_approval_request",4,"b")
        turn, = conv.build()
        self.assertEqual([(g["requested_at"],g["resolved_at"],g["human_resolution"]) for g in turn["human_gates"]],
                         [(when(2),when(3),None),(when(4),None,None)])

    def test_kimi_model_prefix_and_gate_lifecycles(self):
        def loop(typ,sec,**kw):
            return record("context.append_loop_event",sec,event=dict(type=typ,turnId="0",step=1,**kw))
        usage = dict(inputOther=5,inputCacheRead=0,inputCacheCreation=0,output=2)
        rows = [dict(type="metadata",protocol_version="1.5"),
                record("turn.prompt",0,turnId=0,messageId="u",origin={"kind":"user"},input="start"),
                loop("step.begin",1,uuid="llm-step"),
                record("llm.request",2,turnStep="0.1",model="kimi"),
                loop("tool.call",3,name="WaitFor",toolCallId="waiting",args={}),
                record("interaction.request",4,kind="approval",id="perm",request={"turnId":0},toolCallId="waiting"),
                record("interaction.resolved",10,id="perm",response={"decision":"approved"}),
                loop("tool.result",15,toolCallId="waiting",result={"output":"done","isError":False}),
                loop("step.end",16,uuid="end"),
                record("usage.record",17,model="kimi",usage=usage),
                record("llm.request",18,turnStep="0.2",model="kimi"),
                record("usage.record",21,model="kimi",usage=usage),
                record("turn.ended",22,turnId=0)]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"wire.jsonl"
            source.write_text("".join(json.dumps(r)+"\n" for r in rows))
            session = kimi_code._parse_wire(source.parent,source,{},state={"id":"s"})
        turn, = session["turns"]
        self.assertEqual(turn['autonomy_boundary_status'],"complete")
        self.assertEqual([turn['native_turn_id'],turn['steps'][0]['native_turn_id']],["0","0"])
        self.assertEqual([(s['started_at'],s['ended_at']) for s in turn['model_intervals']],
                         [(when(2),when(3)),(when(18),when(21))])
        gate, = turn['human_gates']
        self.assertEqual((gate['requested_at'],gate['resolved_at'],gate['human_resolution']),(when(4),when(10),None))

    def test_dsh_native_run_stream_clock_and_approval_gate(self):
        header = {"type":"session","id":"s","version":4,"isSeeded":False,"delegationDepth":0,"createdAt":when(0)}
        events = [("turn/start",{"turn":0}),("user/message",{"source":{"kind":"user"},"content":"request"}),
                  ("step/start",{"turn":0,"step":1}),
                  ("assistant/message",{"turn":0,"step":1,"stream":[{"type":"chunk","time":when(2)},{"type":"chunk","time":when(3)}],
                                        "message":{"id":"reply","content":"ready"}}),
                  ("tool/call",{"turn":0,"callId":"read","name":"read","arguments":{"path":"doc"}}),
                  ("approval/asked",{"id":"p","callId":"read"}),
                  ("approval/decided",{"id":"p","outcome":"allowed-once"}),
                  ("turn/end",{"turn":0})]
        rows=[header,*[dict(type=kind,data=data,seq=i,time=when(i)) for i,(kind,data) in enumerate(events,1)]]
        stream=io.BytesIO(("\n".join(json.dumps(x) for x in rows)+"\n").encode())
        session,=deepseek_dsh._decode(stream,"file.dsh",{})
        t,=session['turns']
        self.assertEqual(t['native_turn_id'],"0")
        self.assertEqual(t['autonomy_boundary_status'],"complete")
        self.assertEqual(t['model_intervals'][0]['evidence'],"native_model_stream")
        self.assertEqual(t['model_intervals'][0]['ended_at'],when(3))
        self.assertEqual(t['human_gates'][0]['decision'],"allowed-once")
        self.assertIsNone(t['human_gates'][0]['human_resolution'])

    def test_dsh_numbered_run_with_two_inputs_keeps_the_call_at_run_level(self):
        header = dict(type="session",id="s",version=4,delegationDepth=0,createdAt=when(0))
        user = dict(source={"kind":"user"},content="work")
        events = [("turn/start",{"turn":0}), ("user/message",dict(user,id="a")),
                  ("user/message",dict(user,id="b")), ("tool/call",{"turn":0,"callId":"x","name":"read"}),
                  ("tool/result",{"turn":0,"message":{"toolCallId":"x","isError":False,"content":"ok"}}),
                  ("turn/end",{"turn":0})]
        rows = [header,*[dict(type=k,data=d,time=when(i),seq=i) for i,(k,d) in enumerate(events,1)]]
        s, = deepseek_dsh._decode(io.BytesIO(("\n".join(map(json.dumps,rows))+"\n").encode()), "test", {})
        self.assertEqual([t["native_turn_id"] for t in s["turns"]],["0","0"])
        self.assertEqual([t["steps"] for t in s["turns"]],[[],[]])
        pending, = s["unassigned_steps"]
        self.assertEqual((pending["native_turn_id"],pending["outcome"]),("0","success"))

    def test_copilot_only_links_a_native_run_from_an_explicit_parent(self):
        p = copilot_cli._State(Path("test"),{})
        def send(kind, i, **data):
            p.add(dict(type=kind,id=f"e{i}",data=data,timestamp=when(i)))
        send("session.start",1,sessionId="s")
        send("user.message",2,content="alpha",messageId="a")
        send("user.message",3,content="beta",messageId="b")
        send("assistant.turn_start",4,turnId="transaction",originatingMessageId="a")
        send("tool.execution_start",5,turnId="transaction",originatingMessageId="a",
             toolCallId="call",toolName="view",arguments={"path":"file"})
        self.assertEqual(p.turns[0]["native_turn_id"],"transaction")
        self.assertEqual(p.turns[0]["steps"][0]["native_turn_id"],"transaction")
        self.assertNotIn("native_turn_id",p.turns[1])


if __name__=="__main__":
    unittest.main()
