"""Qoder Hooks format and Tencent WorkBuddy's flat task journal. Synthetic inputs only."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from parsers import qoder, workbuddy
from parsers.registry import collect


def put(path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x) + "\n" for x in events))


def qrow(typ, uuid, content, ts="2026-09-12T00:00:00Z"):
    return {"type":typ, "uuid":uuid, "sessionId":"s", "timestamp":ts, "cwd":"/project",
            "message":{"role":typ, "content":content}}


HEADER = {"type":"session_meta", "sessionId":"s", "data":{"meta_type":"session_info","content":{"mode":"agent","session_type":"assistant"}}}
TIME = 1780000000000


def wb_user(sid="s", ts=TIME):
    return dict(type="message", role="user", sessionId=sid, id="u", cwd="/project", timestamp=ts,
                content=[{"type":"input_text","text":"<system-reminder>hidden</system-reminder>\n<user_query>write the file</user_query>"}])


def receipt(inp, out, read):
    return dict(input_tokens=inp, output_tokens=out, total_tokens=inp+out, cache_read_input_tokens=read, cache_creation_input_tokens=0)


def wave():
    prov = {"conversationRequestId":"task", "messageId":"m", "model":"vendor/actual", "requestModelId":"route"}
    msg = {"usage":receipt(24, 6, 21)}
    final = dict(prov, messageId="final", model="vendor/second")
    return [
        wb_user(),
        dict(type="message", role="assistant", id="m", timestamp=TIME+100, parentId="u",
             providerData=prov, message=msg, content=[{"type":"output_text","text":"working"}]),
        *[dict(type="function_call", id="m", callId=cid, name="Write",
               arguments=json.dumps({"file_path":name}), timestamp=TIME+100, parentId="u",
               providerData=prov, message=msg) for cid,name in [("c","one.md"),("d","two.md")]],
        dict(type="function_call_result", callId="c", status="completed", parentId="m", timestamp=TIME+200),
        dict(type="function_call_result", callId="d", status="failed", parentId="m", timestamp=TIME+300),
        dict(type="message", role="assistant", id="final", timestamp=TIME+400, parentId="m",
             providerData=final, message={"usage":receipt(14,3,8)}, content=[{"type":"output_text","text":"done"}]),
    ]


class NativeTasks(unittest.TestCase):
    def test_qoder_role_and_tool_outcomes(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            path = home/".qoder/projects/example/transcript/s.jsonl"
            events = [HEADER, qrow("user","u","do it"), {"type":"progress","data":{"last_assistant_message":"ignored"}},
                      qrow("assistant","a",[{"type":"tool_use","id":"c","name":"search_replace",
                                               "input":{"file_path":"docs/readme.md"}}]),
                      qrow("user","r",[{"type":"tool_result","tool_use_id":"c","is_error":False,"content":"ok"}]),
                      qrow("assistant","done",[{"type":"text","text":"complete"}],"2026-09-12T00:00:01Z"),
                      qrow("user","undated","no date",None)]
            put(path, events)
            before = path.read_bytes()
            audit = {}
            dated, undated = qoder.parse(home,audit)
            self.assertTrue(qoder.matches_discovered(path,before))
            self.assertEqual((dated["client"],dated["session_id"],len(dated["turns"])),("qoder_ide","s",1))
            t, = dated["turns"]
            self.assertEqual((t["assistant_text"],t["duration_sec"],t["usage"]["is_observed"]),("complete",1,False))
            st, = t["steps"]
            self.assertEqual((st["tool_name"],st["write_paths"],st["outcome"]),("search_replace",["/project/docs/readme.md"],"success"))
            self.assertEqual(undated["time_status"],"undated")
            self.assertEqual(path.read_bytes(),before)

    def test_workbuddy_native_wave_session_and_per_response_meters(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            path=root/".workbuddy/projects/p/s.jsonl"
            events=wave()
            put(path,events)
            one,=workbuddy.parse(root,{})
            self.assertEqual(one["client"],"workbuddy")
            t,=one["turns"]
            self.assertEqual(t["user_text"],"write the file")
            self.assertEqual(t["duration_sec"],.4)
            self.assertEqual([s["outcome"] for s in t["steps"]],["success","error"])
            self.assertEqual([e["model_name"] for e in t["usage_events"]],["vendor/actual","vendor/second"])
            self.assertEqual([t["usage"][k] for k in ("input_tokens","cache_read_tokens","cache_write_tokens","output_tokens","total_tokens")],
                             [9,29,0,9,47])
            transfer=root/"elsewhere/capture.jsonl"
            put(transfer,events)
            self.assertTrue(workbuddy.matches_discovered(transfer,transfer.read_bytes()))
            self.assertFalse(workbuddy.matches_discovered(root/".codebuddy/projects/s.jsonl",transfer.read_bytes()))
            copy,=workbuddy.read_discovered(transfer,{})
            self.assertEqual(copy["session_id"],one["session_id"])

    def test_scheduled_and_multi_account_db_and_index_only(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            root=home/".workbuddy-ai"
            for sid in ("scheduled","s"):
                put(root/"projects"/"p"/(sid+".jsonl"), [wb_user(sid)])
            dbpath=root/"workbuddy.db"
            db=sqlite3.connect(dbpath)
            with db:
                db.execute("create table sessions (id text, user_id text, custom_title text)")
                db.executemany("insert into sessions values(?,?,?)",[("s","person-a","edited title"),
                                                                     ("index-only","person-b","archived")])
                db.execute("create table automation_runs (runs_json text)")
                db.execute("insert into automation_runs values(?)",(json.dumps([{"conversationId":"scheduled"}]),))
            db.close()
            before=dbpath.read_bytes()
            audit={}
            session,=workbuddy.parse(home,audit)
            self.assertEqual((session["session_id"],session["title"],session["ownership_status"]),("s","edited title","unverified"))
            self.assertEqual((audit["machine_session_files"],audit["indexed_sessions_without_journal"]),(1,1))
            self.assertEqual(dbpath.read_bytes(),before)

    def test_unknown_receipts_and_redaction(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            one=wave()[0:2]
            one[0]["timestamp"]=None
            one[1]["message"]={"usage":{"total_tokens":18}}
            one[1]["providerData"]={"messageId":"m","requestModelId":"target"}
            internal=wb_user("s",TIME+900)
            internal.update(id="uu", providerData={"skipRun":True})
            path=root/".workbuddy/projects/p/s.jsonl"
            put(path, [*one,internal])
            session,=workbuddy.parse(root,{})
            turn,=session["turns"]
            self.assertEqual(session["time_status"],"undated")
            self.assertEqual(turn["usage"]["total_tokens"],18)
            self.assertIsNone(turn["usage_events"][0]["model_name"])
            self.assertFalse(turn["usage"]["is_exact_split"])

    def test_normal_entry_discovers_both_products(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); home=root/"home"
            put(home/".qoder/projects/p/transcript/s.jsonl",[HEADER,qrow("user","u","question")])
            put(home/".workbuddy/projects/p/s.jsonl",wave())
            records,coverage=collect(home, [], root/"output")
            self.assertEqual(sorted(s["client"] for s in records),["qoder_ide","workbuddy"])
            self.assertEqual(len(coverage["workbuddy"]["claimed_paths"]),1)
