import json
import tempfile
import unittest
from pathlib import Path

from parsers import claude_cowork,openclaw
from metrics.run_steps import run_statistics, run_exclusion_reason


def journal(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(r)+"\n" for r in records))


def event(role, body, second, **fields):
    return dict(type="message",id=f"entry-{second}",timestamp=f"2026-03-01T00:00:{second:02d}Z",
                message=dict(role=role,content=body,**fields))


class AgentSources(unittest.TestCase):
    def test_cowork_terminal_error_and_advertised_tools_do_not_create_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            folder = home/"Library/Application Support/Claude/local-agent-mode-sessions/org/acct/local_one"
            ask = dict(type="user",uuid="u",sessionId="s",promptId="run",timestamp="2026-02-01T12:00:00Z",
                       message={"role":"user","content":"work"})
            journal(folder/".claude/projects/work/s.jsonl",[ask])
            done = dict(type="result",uuid="end",is_error=True,duration_api_ms=0)
            journal(folder/"audit.jsonl",[dict(type="system",subtype="init",tools=["Read"]),ask,done,done])
            folder.with_suffix(".json").write_text(json.dumps({"cliSessionId":"s"}))
            audit = {}
            s, = claude_cowork.parse(home,audit)
            stats = run_statistics([s])
            c = stats["coverage"]["by_client"]["claude_cowork"]
            self.assertEqual((c["human_runs"],c["execution_call_records"],stats["total"]["runs"]),(1,0,0))
            self.assertEqual(audit["sdk_terminal_errors"],1)
            self.assertEqual(audit["sdk_terminal_zero_api_duration"],1)
            self.assertIn("未观测到执行",run_exclusion_reason(c))

    def test_cowork_mirror_can_supply_the_independent_tool_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            folder = home/"Library/Application Support/Claude/local-agent-mode-sessions/org/acct/local_one"
            native = [
                dict(type="user",uuid="u",sessionId="s",promptId="run",timestamp="2026-02-01T12:00:00Z",
                     message={"role":"user","content":"read"}),
                dict(type="assistant",uuid="a",parentUuid="u",sessionId="s",timestamp="2026-02-01T12:00:01Z",
                     message={"role":"assistant","id":"m","content":[{"type":"tool_use","name":"Read","id":"c","input":{}}]})]
            journal(folder/".claude/projects/work/s.jsonl",native)
            receipt = dict(type="user",uuid="r",parentUuid="a",session_id="s",promptId="run",sourceToolAssistantUUID="a",
                           _audit_timestamp="2026-02-01T12:00:02Z", message={"role":"user","content":[
                               {"type":"tool_result","tool_use_id":"c","content":"ok"}]})
            journal(folder/"audit.jsonl",[*native,receipt])
            folder.with_suffix(".json").write_text(json.dumps({"cliSessionId":"s"}))
            s, = claude_cowork.parse(home,{})
            r = run_statistics([s])["total"]
            self.assertEqual((r["runs"],r["human_inputs"],r["observed_steps"]),(1,1,1))

    def test_native_and_audit_only_rows_form_one_cowork_session(self):
        with tempfile.TemporaryDirectory() as temp:
            home=Path(temp)
            folder=home/"Library/Application Support/Claude/local-agent-mode-sessions/org/acct/local_work"
            path=folder/".claude/projects/project/s.jsonl"
            def row(role,uuid,text,n):
                return dict(type=role,uuid=uuid,timestamp=f"2026-02-01T12:00:0{n}Z",
                            message=dict(role=role,content=text))
            native=row("user","main","Please read",2)
            answer=row("assistant","a","Done",3)
            answer["message"].update(id="m",usage=dict(input_tokens=1,output_tokens=2,
                cache_read_input_tokens=3,cache_creation_input_tokens=4))
            journal(path,[native,answer,answer])
            extra=row("user","early","first instruction",1)
            mirrored=[extra,native,answer]
            journal(folder/"audit.jsonl",[dict(r,_audit_timestamp=r["timestamp"]) for r in mirrored])
            metadata=folder.with_suffix(".json")
            metadata.write_text(json.dumps(dict(cliSessionId="s",userSelectedFolders=["/w"])))
            journal(folder/".claude/projects/project/subagents/agent-excluded.jsonl",[extra])
            audit={}
            session,=claude_cowork.parse(home,audit)
            self.assertEqual([t["user_text"] for t in session["turns"]],["first instruction","Please read"])
            self.assertEqual(session["turns"][1]["usage"]["total_tokens"],10)
            self.assertEqual((session["workspace_path"],audit["subagent_files"],audit["mirrored_rows_suppressed"]),("/w",1,2))

    def test_openclaw_human_tool_turn_and_machine_reset(self):
        with tempfile.TemporaryDirectory() as temp:
            home=Path(temp)
            folder=home/".qclaw/agents/main/sessions"
            head=dict(type="session",version=3,id="s",timestamp="2026-03-01T00:00:00Z",cwd="/w")
            ask="Sender (untrusted metadata):\n```json\n{}\n```\n\n[Sun 2026-03-01 10:00 GMT+8] edit this"
            call=dict(type="toolCall",name="exec",id="t",arguments={"command":"touch README.md"})
            a=event("assistant",[call],2,model="m",usage=dict(input=1,cacheRead=2,cacheWrite=3,output=4,totalTokens=10))
            journal(folder/"s.jsonl.reset.2026-03-01",[head,event("user",ask,1),a,a,
                    event("toolResult","ok",3,toolCallId="t",isError=False),
                    event("user","Read HEARTBEAT.md if it exists. Reply HEARTBEAT_OK",4),
                    event("assistant","ok",5,usage=dict(input=50,cacheRead=0,cacheWrite=0,output=2,totalTokens=52))])
            journal(folder/"cron.jsonl",[dict(head,id="cron"),event("user","automated",1)])
            (folder/"sessions.json").write_text(json.dumps({"agent:main:cron:foo":{"sessionId":"cron"}}))
            audit={}
            s,=openclaw.parse(home,audit)
            t,=s["turns"]; step,=t["steps"]
            self.assertEqual((s["client"],t["user_text"],t["usage"]["total_tokens"]),("qclaw","edit this",10))
            self.assertEqual((step["outcome"],step["write_paths"]),("success",["/w/README.md"]))
            self.assertEqual((audit["machine_sessions"],audit["machine_turns"],audit["duplicate_journal_rows"]),(1,1,1))

    def test_openclaw_native_measurements_bind_to_assistant_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/".openclaw/agents/main/sessions"
            count=dict(input=1,cacheRead=2,cacheWrite=3,output=4,totalTokens=10)
            journal(folder/"r.jsonl",[dict(type="session",id="r",version=3,timestamp="2026-01-01T00:00:00Z"),
                    event("user","work",1),
                    event("assistant","a",2,model="one",provider="p",usage=count),
                    event("assistant","b",3,model="two",provider="p",usage=count),
                    event("assistant","c",4,usage=count)])
            session,=openclaw.parse(Path(tmp),{})
            turn,=session["turns"]
            self.assertEqual(turn["usage"]["total_tokens"],30)
            self.assertEqual([(u["model_name"],u["provider"],u["total_tokens"]) for u in turn["usage_events"]],
                             [("one","p",10),("two","p",10),(None,None,10)])


if __name__=="__main__":
    unittest.main()
