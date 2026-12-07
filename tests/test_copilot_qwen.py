"""Native journal protocol fixtures. No local account or running agent required."""
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from parsers import copilot_cli, qwen_code
from parsers.registry import collect
from pipeline.l1_clean import clean

WORK = "/workspace/proj"


def ts(n):
    return f"2026-10-01T01:00:{n:02d}Z"


def write(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def c(n, kind, data, **extra):
    return {"type":kind,"timestamp":ts(n),"id":f"c-{n}","data":data,**extra}


def start(sid):
    return c(0,"session.start",dict(sessionId=sid,copilotVersion="1",producer="copilot-agent",context={"cwd":WORK}))


def q(idx, parent, kind, parts=None, **extra):
    return dict(uuid=idx,parentUuid=parent,sessionId="q",type=kind,cwd=WORK,
                timestamp=extra.pop("time",ts(1)),
                message={"role":"model" if kind=="assistant" else "user","parts":parts or []},**extra)


def copilot_units(i=100,o=5,r=30,w=5):
    return dict(inputTokens=i,outputTokens=o,cacheReadTokens=r,cacheWriteTokens=w)


class NativeJournals(unittest.TestCase):
    def test_copilot_native_events_requests_results_accounting_and_boundaries(self):
        with tempfile.TemporaryDirectory() as td:
            h=Path(td)
            p=h/".copilot/session-state/co/events.jsonl"
            receipts=dict(model="provider/model",apiCallId="ac",cacheTtlSeconds=3600,**copilot_units())
            tool = dict(toolCallId="x",toolName="create",arguments={"path":"STATUS.md"})
            total = {"provider/model":{"usage":copilot_units(i=200,o=10,r=60,w=10)}}
            shutdown = dict(modelMetrics={"child-model":{"usage":copilot_units(i=900)}},
                            agentMetrics={"main":{"modelMetrics":total}})
            records=[
                start("co"), c(1,"user.message",dict(content="original human text",transformedContent="automatic context",
                                                      messageId="prompt",attachments=[{"type":"file","mimeType":"image/png","path":"/pic.png"}])),
                c(2,"assistant.message_delta",{"deltaContent":"dupe"}), c(3,"assistant.message",dict(content="answer",messageId="a")),
                c(4,"assistant.message",dict(content="answer",messageId="a")), c(5,"tool.execution_start",tool),
                c(6,"tool.execution_start",{**tool,"toolCallId":"child"},agentId="child"),
                c(7,"assistant.usage",receipts,ephemeral=True), c(8,"assistant.usage",receipts,ephemeral=True),
                c(9,"user.message",{"content":"autopilot","isAutopilotContinuation":True}),
                c(10,"tool.execution_complete",dict(toolCallId="x",success=True)),
                c(11,"session.usage_info",dict(currentTokens=99999,tokenLimit=500000)),
                c(12,"session.shutdown",shutdown), c(13,"session.shutdown",shutdown),
                c(14,"user.message",dict(content="never",source="skill-anything")),
            ]
            write(p,records)
            audit={}
            s,=copilot_cli.parse(h,audit)
            t,=s["turns"]
            self.assertEqual((s["client"],s["session_id"],t["user_text"]),("github_copilot_cli","co","original human text"))
            self.assertEqual((t["image_count"],t["attached_files"],t["assistant_text"]),(1,["/pic.png"],"answer"))
            self.assertEqual((len(t["steps"]),t["steps"][0]["outcome"],t["steps"][0]["write_paths"]),(1,"success",[WORK+"/STATUS.md"]))
            self.assertEqual((t["usage"]["input_tokens"],t["usage"]["total_tokens"]),(65,105))
            self.assertEqual(t["usage_events"][0]["cache_write_1h_tokens"],5)
            self.assertEqual(s["unallocated_usage"]["total_tokens"],105)
            self.assertFalse(s["unallocated_usage_events"][0]["is_single_request"])
            self.assertEqual((audit["duplicate_usage_receipts"],audit["child_events"]),(1,1))

    def test_copilot_machine_user_envelopes_preserve_only_independent_humans(self):
        with tempfile.TemporaryDirectory() as td:
            h=Path(td);f=h/".copilot/session-state/x/events.jsonl"
            write(f,[start("x"),c(1,"user.message",{"content":"kickoff","agentAuthored":True}),
                     c(2,"assistant.message",{"content":"automatic work"}),c(3,"user.message",{"content":"my question"}),
                     c(4,"session.shutdown",{"modelMetrics":{"m":{"usage":copilot_units()}}})])
            s,=copilot_cli.parse(h,{})
            self.assertEqual([t["user_text"] for t in s["turns"]],["my question"])
            self.assertNotIn("unallocated_usage",s)
            header=start("x")
            header["data"]["detachedFromSpawningParentSessionId"]="parent"
            write(f,[header,c(1,"user.message",{"content":"scheduled summary"})])
            self.assertEqual(list(copilot_cli.parse(h,{})),[])

    def test_copilot_unknown_cost_and_late_tool_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"export.jsonl"
            write(f,[start("co"),c(1,"user.message",{"content":"one","messageId":"p1"}),
                     c(2,"assistant.message",dict(content="",outputTokens=999,toolRequests=[{"name":"view","arguments":{"path":"a.txt"},"toolCallId":"x"}])),
                     c(3,"user.message",dict(content="two",messageId="p2")),
                     c(4,"tool.execution_complete",dict(toolCallId="x",success=False)),
                     c(5,"assistant.message",dict(content="first done",originatingMessageId="p1"))])
            s,=copilot_cli.read_discovered(f,{})
            self.assertEqual(s["turns"][0]["steps"][0]["outcome"],"error")
            self.assertIsNone(s["turns"][0]["steps"][0]["timestamp"])

            self.assertEqual(s["turns"][0]["assistant_text"],"first done")
            self.assertFalse(s["turns"][0]["usage"]["is_observed"])
            self.assertFalse(s["turns"][1]["steps"])

    def test_historical_flat_files_require_recognized_event_schema(self):
        with tempfile.TemporaryDirectory() as td:
            home=Path(td)
            write(home/".copilot/session-state/old-id.jsonl",[start("historical"),c(1,"user.message",{"content":"old question"})])
            unknown=home/".copilot/history-session-state/unparsed.jsonl"
            write(unknown,[{"type":"unknown_old_protocol","text":"do not guess"}])
            audit={}
            out,=copilot_cli.parse(home,audit)
            self.assertEqual(out["session_id"],"historical")
            self.assertEqual(audit["unrecognized_historical_files"],[str(unknown)])

    def test_manual_tool_not_counted_and_unknown_model_receipt_not_rebilled(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"export.jsonl"
            write(f,[start("co"),c(1,"user.message",{"content":"work"}),
                     c(2,"tool.user_requested",{"toolName":"bash","toolCallId":"shell"}),
                     c(3,"tool.execution_start",{"toolName":"bash","toolCallId":"shell"}),
                     c(4,"tool.execution_complete",{"toolCallId":"shell","success":True}),
                     c(5,"assistant.usage",copilot_units()),
                     c(6,"session.shutdown",{"modelMetrics":{"m":{"usage":copilot_units()}}})])
            s,=copilot_cli.read_discovered(f,{})
            self.assertFalse(s["turns"][0]["steps"])
            self.assertEqual(s["turns"][0]["usage"]["total_tokens"],105)
            self.assertNotIn("unallocated_usage",s)

    def test_qwen_native_projected_prompt_tools_reasoning_and_exact_native_usage(self):
        with tempfile.TemporaryDirectory() as td:
            h=Path(td); f=h/".qwen/projects/p/chats/q.jsonl"
            records=[
                q("u",None,"user",[{"text":"expanded secret system context"}, {"inlineData":{"mimeType":"image/png","data":"ignored"}}],
                  provenance="real_user",systemPayload={"displayText":"inspect","attachmentReferences":[{"type":"image","mimeType":"image/png"}]}),
                q("a","u","assistant",[{"text":"hidden","thought":True},{"text":"answer"},
                                       {"functionCall":{"name":"replace","id":"cid","args":{"file_path":"README.md"}}}],
                  time=ts(2),model="first",usageMetadata={"promptTokenCount":100,"cachedContentTokenCount":30,"candidatesTokenCount":20,"thoughtsTokenCount":5,"totalTokenCount":120}),
                q("x","a","tool_result",[{"functionResponse":{"name":"replace","id":"cid","response":{"output":"ok"}}}],
                  time=ts(3),toolCallResult={"status":"success","callId":"cid"}),
                q("b","x","assistant",[{"text":"done"}],time=ts(4),model="second",
                  usageMetadata={"promptTokenCount":50,"cachedContentTokenCount":10,"candidatesTokenCount":6,"thoughtsTokenCount":4,"totalTokenCount":60}),
                q("child","u","assistant",[{"text":"child output"}],agentId="sub",isSidechain=True),
                q("mod","u","user",[{"text":"machine"}],provenance="mod_prompt"),
                q("machine","mod","assistant",[{"text":"ignore"}],time=ts(5)),
            ]
            write(f,[*records,records[1]])
            a={};s,=qwen_code.parse(h,a);t,=s["turns"]
            self.assertEqual((s["client"],t["user_text"],t["image_count"]),("qwen_code","inspect",1))
            self.assertEqual(t["assistant_text"],"answer\ndone")
            self.assertEqual((t["usage"]["input_tokens"],t["usage"]["cache_read_tokens"],t["usage"]["output_tokens"],t["usage"]["total_tokens"]),(110,40,30,180))
            self.assertEqual([e["model_name"] for e in t["usage_events"]],["first","second"])
            self.assertEqual(t["steps"][0]["write_paths"],[WORK+"/README.md"])
            self.assertEqual((t["steps"][0]["outcome"],a["duplicate_record_ids"]),("success",1))

    def test_qwen_parent_tree_ownership_and_child_session(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"foo.jsonl"
            records=[q("root",None,"user",[{"text":"earlier"}]),q("other","root","user",[{"text":"later"}],time=ts(2)),
                     q("late","root","assistant",[{"text":"earlier's result"}],time=ts(3)),
                     q("next","other","assistant",[{"text":"later's result"}],time=ts(4),
                       usageMetadata={"totalTokenCount":444})]
            write(f,records)
            s,=qwen_code.read_discovered(f,{})
            self.assertEqual([t["assistant_text"] for t in s["turns"]],["earlier's result","later's result"])
            self.assertEqual(s["turns"][1]["usage"]["total_tokens"],444)
            self.assertFalse(s["turns"][1]["usage"]["is_exact_split"])
            write(f,[*records,q("spawn",None,"system",subtype="parent_session",systemPayload={"parentSessionId":"boss"})])
            self.assertEqual(list(qwen_code.read_discovered(f,{})),[])

    def test_native_discovery_moved_logs_and_fork_tail(self):
        with tempfile.TemporaryDirectory() as td:
            h=Path(td)/"h";h.mkdir(); ext=Path(td)/"relocated";ext.mkdir()
            parent=q("user1",None,"user",[{"text":"first"}],provenance="real_user")
            shared={**parent, "sessionId":"qfork","forkedFrom":{"sessionId":"q","messageUuid":"user1"}}
            tail={**q("user2","user1","user",[{"text":"next"}],time=ts(2)), "sessionId":"qfork"}
            write(h/".qwen/projects/p/chats/q.jsonl",[parent]);write(ext/"odd-name.jsonl",[shared,tail])
            write(ext/"other-log.jsonl",[start("gh"), c(1,"user.message",dict(content="From Copilot"))])
            records,_=collect(h,[ext],Path(td)/"out")
            canon,_=clean(records,home=h,since=datetime.fromisoformat("2026-01-01T00:00:00Z"))
            actual={s["session_id"]:[t["user_text"] for t in s["turns"]] for s in canon}
            self.assertEqual(actual,{"q":["first"],"qfork":["next"],"gh":["From Copilot"]})
