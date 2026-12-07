import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from metrics.m_layer import compute
from parsers import qwen_work
from parsers.registry import collect
from pipeline.l1_clean import clean, instant
from pipeline.source_records import mirrors


def desktop_database(path, engine, rows, *, creation_times=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE sub_chats(id TEXT PRIMARY KEY, session_id TEXT, model_level TEXT, ext TEXT)")
        conn.execute("CREATE TABLE messages(id TEXT PRIMARY KEY, sub_chat_id TEXT, sequence INTEGER, role TEXT, parts TEXT, updated_at INTEGER)")
        binding = {"hostSessionId":"host", "subChatId":"sc", "nativeSessionId":"runtime", "engineId":"opencode",
                   "storageNamespace":str(engine)}
        conn.execute("INSERT INTO sub_chats VALUES (?,?,?,?)",("sc","host","flash",json.dumps({"engineSessionBindingV1":binding})))
        conn.executemany("INSERT INTO messages VALUES (?,?,?,?,?,?)", [
            (f"ui-{i}","sc",i,role,json.dumps(parts),1770000001+i) for i,(role,parts) in enumerate(rows)])
        if creation_times:
            conn.execute("ALTER TABLE messages ADD COLUMN created_at INTEGER")
            conn.execute("UPDATE messages SET created_at=updated_at")


def flash_database(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE session(id TEXT PRIMARY KEY,time_created INTEGER,parent_id TEXT,directory TEXT,title TEXT)")
        conn.execute("CREATE TABLE message(id TEXT PRIMARY KEY,session_id TEXT,time_created INTEGER,data TEXT)")
        conn.execute("CREATE TABLE part(id TEXT PRIMARY KEY,session_id TEXT,message_id TEXT,data TEXT)")
        conn.execute("INSERT INTO session VALUES ('runtime',1770000001000,NULL,'/work','Example')")
        conn.execute("INSERT INTO session VALUES ('child',1770000001000,'runtime','/work','child')")
        for sid in ("runtime","child"):
            conn.execute("INSERT INTO message VALUES (?,?,?,?)",(sid+"-u",sid,1770000001000,json.dumps({"role":"user"})))
            conn.execute("INSERT INTO part VALUES (?,?,?,?)",(sid+"-p1",sid,sid+"-u",json.dumps({"type":"text","text":"implement it"})))
        first = {"input":70,"output":9,"reasoning":2,"cache":{"read":21,"write":3}}
        last = {"input":12,"output":20,"reasoning":0,"cache":{"read":90,"write":0}}
        payload = {"role":"assistant","parentID":"runtime-u","modelID":"route-only","tokens":last}
        conn.execute("INSERT INTO message VALUES ('a','runtime',1770000002000,?)",(json.dumps(payload),))
        for i,part in enumerate((
            {"type":"tool","tool":"Read","callID":"tool-1","state":{"status":"completed","input":{"file_path":"file.txt"},
                "time":{"start":1770000001100,"end":1770000001300}}},
            {"type":"step-finish","tokens":first},{"type":"step-finish","tokens":last},{"type":"text","text":"Done"},
        )):
            conn.execute("INSERT INTO part VALUES (?,?,?,?)",(f"a-{i}","runtime","a",json.dumps(part)))


class QwenWork(unittest.TestCase):
    def test_desktop_mirror_engine_receipts_and_independent_followup(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)/"home"
            engine = home/".qwenworkcn"/qwen_work.FLASH_PATH
            ui = home/"Library/Application Support/QwenWorkCN/data/agents.db"
            flash_database(engine)
            desktop_database(ui,engine,[("user",[{"type":"text","text":"implement it"}]),
                ("assistant",[{"type":"tool-Read","toolCallId":"tool-1","output":{"ok":True}},{"type":"text","text":"Done"}]),
                ("user",[{"type":"text","text":"one more question"}])])
            before={p:p.read_bytes() for p in (engine,ui)}
            rows,cov=collect(home,[],Path(tmp)/"out")
            self.assertEqual({p:p.read_bytes() for p in before},before)
            self.assertEqual(cov["qwen_work"]["mirrored_host_inputs"],1)
            self.assertEqual(cov["qwen_work"]["bound_engine_subchats"],1)
            s,=rows
            self.assertEqual((s["client"],s["session_id"]),("qwen_work","host"))
            self.assertEqual([t["user_text"] for t in s["turns"]],["implement it","one more question"])
            t=s["turns"][0]
            self.assertEqual(len(t["steps"]),1)
            self.assertFalse(s["tools_observed"])
            self.assertEqual([e["total_tokens"] for e in t["usage_events"]],[105,122])
            self.assertEqual(t["usage"]["total_tokens"],227)
            self.assertEqual(t["steps"][0]["outcome"],"success")
            cleaned,_=clean(rows,home=home,since=instant("2026-01-01T00:00:00Z"))
            m1=compute(cleaned,home=home)[0]["M1"]
            self.assertEqual(m1["token_usage"]["total"]["unpriced_tokens"],227)

    def test_native_ui_partial_fields_and_request_only_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            ui=home/".config/QwenWorkCN/data/agents.db"
            desktop_database(ui,home/"absent.db",[("assistant",[{"type":"text","text":"initial UI"}]),
                ("user",[{"type":"text","text":"first"}]),("assistant",[
                    {"type":"tool-Thinking","text":"internal"},
                    {"type":"tool-Read","toolCallId":"c","output":{"ok":True}},
                    {"type":"text","text":"answer"}])],creation_times=False)
            (s,)=qwen_work.parse(home,{})
            t,=s["turns"]
            self.assertEqual(t["assistant_text"],"answer")
            self.assertEqual(len(t["steps"]),1)
            self.assertIsNone(t["steps"][0]["timestamp"])
            self.assertFalse(t["usage"]["is_observed"])
            self.assertIsNone(t["timestamp"])
            self.assertEqual(s["time_status"],"undated")
            self.assertTrue(t["host_updated_at"])
            self.assertFalse(s["tools_observed"])

    def test_denied_tools_and_low_evidence_mirrors(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            engine = home/".qwenworkcn"/qwen_work.FLASH_PATH
            ui = home/".config/QwenWorkCN/data/agents.db"
            flash_database(engine)
            desktop_database(ui,engine,[("user",[{"type":"text","text":"implement it"}]),
                ("assistant",[{"type":"text","text":"An independent reply"}] + [
                 {"type":"tool-Write","toolCallId":state,"state":state} for state in
                 ("approval-requested","input-streaming","output-denied")])])
            with closing(sqlite3.connect(ui)) as db, db:
                db.execute("UPDATE messages SET created_at=created_at+86400,updated_at=updated_at+86400")
            session, = qwen_work.parse(home,{})
            self.assertEqual(len(session["turns"]),2)
            self.assertEqual(len(session["turns"][1]["steps"]),0)
            with closing(sqlite3.connect(ui)) as db, db:
                db.execute("CREATE TABLE sessions(id TEXT, is_scheduled_task BOOLEAN)")
                db.execute("INSERT INTO sessions VALUES ('host',1)")
            self.assertEqual(list(qwen_work.parse(home,{})),[])

    def test_explicit_backup_preserves_display_runtime_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home, backup = root/"home",root/"backup"
            home.mkdir()
            engine = backup/".qwenworkcn"/qwen_work.FLASH_PATH
            flash_database(engine)
            ui = backup/".config/QwenWorkCN/data/agents.db"
            desktop_database(ui,Path("/previous/home/.qwenworkcn")/qwen_work.FLASH_PATH,
                             [("user",[{"type":"text","text":"implement it"}])])
            rows,cov=collect(home,[backup],root/"out")
            self.assertEqual([(r["client"],r["session_id"]) for r in rows],[("qwen_work","host")])
            self.assertEqual(cov["qwen_work"]["mirrored_host_inputs"],1)
            with closing(sqlite3.connect(engine)) as db, db:
                db.execute("UPDATE part SET data=? WHERE json_extract(data,'$.type')='step-finish'",
                           (json.dumps({"type":"step-finish"}),))
            rows,_=collect(home,[backup],root/"out")
            event, = rows[0]["turns"][0]["usage_events"]
            self.assertEqual(event["total_tokens"],122)
            self.assertFalse(event["is_single_request"])

    def test_flash_session_rollup_adds_only_the_remainder_without_assigning_a_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            engine = home/".qwenworkcn"/qwen_work.FLASH_PATH
            flash_database(engine)
            with closing(sqlite3.connect(engine)) as db, db:
                db.execute("DELETE FROM session WHERE id='child'")
                for key in ("tokens_input","tokens_cache_read","tokens_cache_write","tokens_output","tokens_reasoning"):
                    db.execute(f"ALTER TABLE session ADD COLUMN {key} INTEGER")
                db.execute("UPDATE session SET tokens_input=85,tokens_cache_read=111,tokens_cache_write=3,tokens_output=29,tokens_reasoning=2")
            s,=qwen_work.parse(home,{})
            self.assertEqual(s["turns"][0]["usage"]["total_tokens"],227)
            self.assertEqual(s["unallocated_usage"]["total_tokens"],3)
            self.assertNotIn("model_name",s["unallocated_usage"])

    def test_legacy_is_not_reimported_as_claude(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)/"home"
            file=home/".qwenworkcn/projects/project/s.jsonl"
            file.parent.mkdir(parents=True)
            common={"sessionId":"s","isSidechain":False,"timestamp":"2026-08-07T08:00:00Z"}
            data=[{**common,"type":"user","uuid":"u","message":{"role":"user","content":[{"type":"text","text":"example"}]}},
                  {**common,"type":"assistant","uuid":"a","message":{"role":"assistant","id":"m","model":"example",
                   "content":"ok","usage":{"input_tokens":1,"output_tokens":2,"cache_creation_input_tokens":0,"cache_read_input_tokens":0}}}]
            file.write_text("".join(json.dumps(row)+"\n" for row in data))
            rows,report=collect(home,[],Path(tmp)/"out")
            (row,)=rows
            self.assertEqual(row["client"],"qwen_work")
            joined,_=clean(mirrors(rows)[0],home=home,since=instant("2026-01-01T00:00:00Z"))
            event,=joined[0]["turns"][0]["usage_events"]
            self.assertEqual((event["model_name"],event["total_tokens"]),("example",3))
            self.assertIn(str(file),report["qwen_work"]["claimed_paths"])
            bridge = home/".claude/projects/qwenworkcn/s.jsonl"
            bridge.parent.mkdir(parents=True)
            bridge.write_bytes(file.read_bytes())
            candidates,_ = collect(home, [], Path(tmp)/"out")
            kept,audit = clean(candidates,home=home,since=instant("2026-01-01T00:00:00Z"))
            self.assertEqual([s["client"] for s in kept],["qwen_work"])
            self.assertEqual(audit["dedup_decisions"][0]["action"],"duplicate")
            self.assertEqual(kept[0]["turns"][0]["usage"]["total_tokens"],3)
