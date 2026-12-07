"""Native-shape fixtures based on Alibaba LoongSuite Pilot's doubao-work-fixture.ts and content tests."""
import json
from pathlib import Path
import tempfile
import unittest

from parsers import doubao_work as work
from parsers.registry import collect


QUERY = 1772445600000  # 2026-03-02 10:00 UTC
AT = "2026-03-02T10:00:00.010Z"


def trajectory(root, cid, rows, demands=(), *, namespace=".doubaowork", profile="Default", actor="m_root"):
    folder=root/profile/namespace/"agent_mode/workspace/.sessions"/cid/"agents"/actor/"system"
    folder.mkdir(parents=True)
    path=folder/"trajectory.jsonl"
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    if demands:
        (folder/"assignment.md").write_text("# Assignment\n"+"".join(f"## [{ts}] 需求\n{text}\n" for ts,text in demands))
    return path


def office(event, ms, cid, **extra):
    data=dict(chat_session_id="request1",query_send_timestamp=QUERY,conversation_id=cid,
              send_local_message_id="local-q", **extra)
    return line("office",ms,{"version":1,"type":"event","level":"info","eventName":event,"meta":data})


def line(kind, ms, payload):
    header = f"[100:200:0302/1800{ms//1000:02d}.{ms%1000:03d}123:INFO:FRONTEND(0)] [neotix] "
    body=json.dumps(payload,separators=(",",":"))
    return (header+'[office-api-logger] "[webview][unknown][flow-web][logifier-report]: '+body+'", source: (0)\n'
            if kind=="office" else header+'[agent-task] "'+body+'", source: local-file-local-tools-sse-wiring.ts (0)\n')


def sdk(root, lines):
    folder=root/"sdk_storage/log"
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"saman_frontend_2026.0302.0.log").write_text("".join(lines))


class DoubaoWork(unittest.TestCase):
    def test_work_loads_main_assignment_and_pairs_actual_callbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)/"home"; root=home/"Library/Application Support/DoubaoWork"
            q="synthetic demand"
            path=trajectory(root,"c1",[
                {"role":"assistant","tool_calls":[{"id":"c","function":{"name":"Write","arguments":{"file_path":"/project/note.md"}}},
                                                   {"id":"b","function":{"name":"Read","arguments":{"file_path":"/project/a.md"}}}]},
                {"role":"tool","tool_call_id":"c","content":"private file body"},
                {"role":"tool","tool_call_id":"b","content":"receipt without status"},
                {"role":"assistant","content":"done"},
            ],[(AT,q)])
            # Same native task also contains an independent actor; never count its supplied role=user.
            trajectory(root,"c1",[{"role":"user","content":"child prompt"}],[(AT,"child prompt")],actor="s_leaf")
            sdk(root,[
                office("on_message_session_start",0,"c1"),
                office("on_message_sending_start",3,"c1"),
                line("tool",100,dict(event="toolcall",data=dict(name="Write",status="received",tcid="c",sandbox_id="sandbox",agent_id="request1"))),
                line("tool",200,dict(event="toolcall",data=dict(name="Write",status="success",phase="execution_settled",toolCallID="c",sandbox_id="sandbox"))),
                office("on_message_session_end",1800,"c1")])
            before={p:p.read_bytes() for p in root.rglob("*") if p.is_file()}
            sessions,coverage=collect(home,[],Path(tmp)/"out")
            self.assertEqual(len(sessions),1)
            s=sessions[0]; t,=s["turns"]
            self.assertEqual((s["client"],s["session_id"],s["ownership_status"]),("doubao_work","c1","local_native"))
            self.assertEqual((t["user_text"],t["assistant_text"]),(q,"done"))
            self.assertEqual([step["outcome"] for step in t["steps"]],["success","unknown"])
            self.assertEqual([step["timestamp"] for step in t["steps"]],[None,None])
            self.assertIsNone(t["duration_sec"]);self.assertIsNone(t["model_name"]);self.assertFalse(t["usage"]["is_observed"])
            self.assertEqual(t["steps"][0]["result"],"private file body")
            self.assertIn(str(path),coverage["doubao_work"]["claimed_paths"])
            self.assertEqual(coverage["doubao_work"]["child_trajectories_excluded"],1)
            self.assertTrue(all(p.read_bytes()==v for p,v in before.items()))

    def test_doubao_app_work_namespace_and_skill_uri_expansion(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            root=home/"AppData/Local/Doubao/User Data"
            q="run [design](skill://design?x=1)"
            trajectory(root,"c2",[
                {"role":"user","content":"run [design](/tmp/.doubao/agent_mode/workspace/.skills/design/SKILL.md)"},
                {"role":"assistant","content":"first"},
                {"role":"user","content":"<system-reminder>background completion</system-reminder>"},
                {"role":"assistant","content":"do not append"},
                {"role":"user","content":"second"},
                {"role":"assistant","content":"last"},
            ],[(AT,q),(AT,"<system-reminder>background completion</system-reminder>"),
               ("2026-03-02T10:00:03Z","second")],namespace=".doubao",profile="Profile 3")
            sdk(root,[office("on_message_sending_start",0,"ordinary",mode_type="fast")])
            result,=work.parse(home,{})
            self.assertEqual(result["client"],"doubao_app_work")
            self.assertEqual([t["user_text"] for t in result["turns"]],[q,"second"])
            self.assertEqual([t["assistant_text"] for t in result["turns"]],["first","last"])

    def test_relocated_without_clock_and_child_only_never_leak_to_generic_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive=Path(tmp)/"export"
            main=trajectory(archive,"native",[{"role":"user","content":"keep text"},{"role":"assistant","content":"response"}])
            child=trajectory(archive,"native",[{"role":"user","content":"exclude"}],actor="o_child")
            s,=work.read_discovered(main,{})
            self.assertEqual(s["time_status"],"undated")
            self.assertIsNone(s["turns"][0]["timestamp"])
            self.assertEqual(list(work.read_discovered(child,{})),[])
            self.assertTrue(work.matches_discovered(child,b""))
            self.assertFalse(work.matches_discovered(archive/"trajectory.jsonl",b'{"role":"user"}'))

    def test_windows_dispatch_receipt_and_conflicting_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp); root=home/"AppData/Local/DoubaoWork/User Data"
            trajectory(root,"c1",[
                {"role":"user","content":"request"},
                {"role":"assistant","tool_calls":[{"id":"id-one","function":{"name":"PowerShell","arguments":{}}},
                                                   {"id":"id-two","function":{"name":"Read","arguments":{}}}]},
                {"role":"tool","tool_call_id":"id-one","content":"delivered"},
            ],[(AT,"request")])
            def dispatch(mid, sandbox):
                payload = json.dumps(dict(status="start",isNewSse=True,delivery="dispatcher",
                                          agentId="r1", toolCallID=mid, conversationId="c1", sandboxId=sandbox))
                return f'[100:200:0302/180000.010:INFO:CONSOLE(0)] [neotix] "Event: agent_sandbox_toolcall_exec {payload}", source: (0)\n'
            def settled(mid, sandbox):
                return line("tool",200,dict(event="toolcall",data=dict(name="Bash",phase="execution_settled",
                            status="failed",toolCallID=mid,sandbox_id=sandbox)))
            sdk(root,[dispatch("id-one","s1"),settled("id-one","s1"),
                      dispatch("id-two","s1"),dispatch("id-two","s2"),settled("id-two","s1")])
            session,=work.parse(home,{})
            a,b=session["turns"][0]["steps"]
            self.assertEqual((a["tool_name"],a["outcome"]),("PowerShell","error"))
            self.assertEqual(b["outcome"],"unknown")

    def test_no_profile_guess_and_no_implied_human_from_submit_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp);root=home/"Library/Application Support/DoubaoWork"
            for profile in ("Default","Profile 1"):
                trajectory(root,"shared",[{"role":"user","content":"same"}],[(AT,"same")],profile=profile)
            sdk(root,[office("on_message_sending_start",0,"unconfirmed",mode_type="work_task")])
            got=list(work.parse(home,{}))
            self.assertEqual(len(got),3)
            self.assertTrue(all(s["ownership_status"]=="unverified" for s in got))
            self.assertEqual(len({s["session_id"] for s in got}),3)
            meta=next(s for s in got if s["session_id"]=="unconfirmed")
            self.assertFalse(meta["text_observed"])
