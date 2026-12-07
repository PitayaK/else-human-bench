import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from parsers import deepseek_dsh as dsh, gemini


class DshEvents(unittest.TestCase):
    def stream(self, depth=0):
        header = {"type":"session", "version":4, "id":"s", "createdAt":1795000000000,
                  "cwd":"/project", "delegationDepth":depth, "isSeeded":False}
        events = [
            ("user/message", {"source":{"kind":"runtime-context"}, "content":[{"type":"text","text":"injected"}]}),
            ("user/message", {"id":"u1", "source":{"kind":"user"}, "content":[{"type":"text","text":"edit"}]}),
            ("assistant/message", {"message":{"id":"a1", "source":{"model":"example"},"content":[
                {"type":"text","text":"okay"}, {"type":"tool-call","name":"write","id":"1"}]},
                "usage":{"inputTokens":1,"cacheReadTokens":2,"cacheWriteTokens":3,"outputTokens":4,"totalTokens":10}}),
            ("tool/call", {"callId":"1", "name":"write", "arguments":json.dumps({"path":"README.md"})}),
            ("tool/result", {"message":{"toolCallId":"1","isError":False,"content":[]}}),
            ("turn/end", {}),
        ]
        return '\n'.join(json.dumps(v) for v in [header,*[
            {"type":typ,"seq":i,"time":1795000000000+i*1000,"data":data}
            for i,(typ,data) in enumerate(events,1)]]).encode()

    def test_native_single_turn_and_archive_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"renamed.jsonl"
            p.write_bytes(self.stream())
            self.assertTrue(dsh.matches_discovered(p,p.read_bytes()))
            audit={}
            s,=list(dsh.read_discovered(p,audit))
            t,=s["turns"]
            st,=t["steps"]
            self.assertEqual(st["write_paths"],["/project/README.md"])
            self.assertEqual(st["outcome"],"success")
            self.assertEqual((t["user_text"], t["assistant_text"], t["duration_sec"]),("edit","okay",4))
            self.assertEqual(t["usage"]["total_tokens"],10)
            self.assertTrue(t["usage"]["is_exact_split"])
            self.assertEqual(audit["injected_user_envelopes"],1)
            p.write_bytes(self.stream(depth=1))
            self.assertEqual(list(dsh.read_discovered(p,{})),[])

    def test_multiple_model_messages_in_dsh_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"native.jsonl"
            rows=[json.loads(l) for l in self.stream().splitlines()]
            msg=rows[3]
            second=json.loads(json.dumps(msg))
            second["seq"],second["data"]["message"]["id"]=21,"a2"
            second["data"]["message"]["source"]={"provider":"p","model":"second"}
            missing=json.loads(json.dumps(second))
            missing["seq"],missing["data"]["message"]["id"]=22,"a3"
            missing["data"]["message"].pop("source")
            rows[4:4]=[second,missing]
            path.write_text("\n".join(json.dumps(e) for e in rows))
            session,=dsh.read_discovered(path,{})
            turn,=session["turns"]
            self.assertEqual(turn["usage"]["total_tokens"],30)
            self.assertEqual([(r["model_name"],r["is_single_request"]) for r in turn["usage_events"]],
                             [("example",True),("second",True),(None,True)])

    def test_request_time_bracket_requires_matching_native_turn_and_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"dsh.jsonl"
            rows = [json.loads(line) for line in self.stream().splitlines()]
            msg = rows[3]
            msg["data"].update(turn=1,step=3)
            start = dict(type="step/start", seq=10, time=msg["time"]-1000, data={"turn":1,"step":3})
            unrelated = dict(type="step/start",seq=11,time=msg["time"]-500,data={"turn":2,"step":3})
            rows[3:3] = [start,unrelated]
            path.write_text("\n".join(map(json.dumps,rows)))
            session, = dsh.read_discovered(path,{})
            receipt, = session["turns"][0]["usage_events"]
            self.assertEqual(receipt["request_not_before"],dsh.utc(start["time"]))
            self.assertEqual(receipt["timestamp"],dsh.utc(msg["time"]))
            self.assertNotIn("request_timestamp",receipt)
            msg["data"]["step"] = 4
            path.write_text("\n".join(map(json.dumps,rows)))
            session, = dsh.read_discovered(path,{})
            self.assertNotIn("request_not_before",session["turns"][0]["usage_events"][0])

    @unittest.skipUnless(dsh.zstd, "Requires standard-library zstd")
    def test_compressed_unknown_filename_and_invalid_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"backup.zstd"
            p.write_bytes(dsh.zstd.compress(self.stream()))
            self.assertTrue(dsh.matches_discovered(p,p.read_bytes()))
            self.assertEqual(len(list(dsh.read_discovered(p,{}))),1)
            p.write_bytes(dsh.MAGIC+b'garbage')
            audit={}
            self.assertEqual(list(dsh.read_discovered(p,audit)),[])
            self.assertTrue(audit.get("read_errors"))


class GeminiLocal(unittest.TestCase):
    def test_native_store_preserves_roles_without_decrypting_or_touching_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"ChatInfo2.store"
            db=sqlite3.connect(p)
            db.execute("pragma journal_mode=WAL")
            db.execute("create table ZCHATINFOSTOREDMODEL(ZCHATUUID text)")
            db.execute("create table ZCHATMESSAGESTOREDMODEL (Z_PK integer primary key, ZCHATUUID text,"
                       " ZMESSAGEUUID text, ZISUSERTURN integer, ZCREATEDTIME real, ZMESSAGEINDEX integer)")
            db.executemany("insert into ZCHATINFOSTOREDMODEL values (?)",[("a",),("b",)])
            db.executemany("insert into ZCHATMESSAGESTOREDMODEL values (?,?,?,?,?,?)",
                           [(1,"a","m1",1,1,0),(2,"a","assistant",0,2,1),(3,"a","m2",1,4,2)])
            db.commit()
            before = {n.name: n.stat().st_mtime_ns for n in p.parent.iterdir()}
            audit={}
            s,=list(gemini.read_discovered(p,audit))
            self.assertEqual(before,{n.name:n.stat().st_mtime_ns for n in p.parent.iterdir()})
            self.assertEqual(len(s["turns"]),2)
            self.assertEqual(s["turns"][0]["timestamp"],"2001-01-01T00:00:01+00:00")
            self.assertFalse(s["text_observed"])
            self.assertFalse(s["tools_observed"])
            self.assertIsNone(s["turns"][0]["duration_sec"])
            self.assertEqual(audit["desktop_index_only_sessions"],1)
            self.assertEqual(audit["wal_snapshots"],1)
            db.close()

    def test_export_date_does_not_date_the_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"renamed.md"
            p.write_text("# Gemini conversation\n> 导出时间：2026-05-10\n## Turn 1\n### User\n"
                         "talk\n```md\n### Gemini\n```\n### Gemini\nanswer\n## Turn 2\n### User\nnext")
            self.assertTrue(gemini.matches_discovered(p,p.read_bytes()))
            r,=gemini.read_discovered(p,{})
            self.assertEqual(r["time_status"],"undated")
            self.assertEqual(r["exported_on"],"2026-05-10")
            self.assertEqual(len(r["turns"]),2)
            self.assertIsNone(r["turns"][0]["timestamp"])
            self.assertIn("### Gemini",r["turns"][0]["user_text"])
            self.assertEqual(r["turns"][0]["assistant_text"],"answer")

    def test_native_token_splits_require_observable_arithmetic(self):
        turn = gemini.make_turn("2026-05-01T00:00:00+00:00", "hello")
        gemini._add_tokens(turn, dict(input=20, cached=6, output=1, thoughts=2, tool=0, total=23))
        self.assertEqual((turn["usage"]["input_tokens"], turn["usage"]["cache_read_tokens"],
                          turn["usage"]["output_tokens"]), (14,6,3))
        self.assertTrue(turn["usage"]["is_exact_split"])
        gemini._add_tokens(turn, dict(total=19))
        self.assertEqual(turn["usage"]["total_tokens"],42)
        self.assertFalse(turn["usage"]["is_exact_split"])

    def test_cli_jsonl_patches_do_not_duplicate_bills_or_tool_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"unknown.jsonl"
            rows=[{"sessionId":"id","projectHash":"hash","kind":"main"},
                  {"type":"user","id":"u1","content":[{"text":"first"}],"timestamp":"2026-01-01T00:00:00Z"},
                  {"type":"user","id":"ctx","content":"<hook_context>machine</hook_context>","timestamp":"2026-01-01T00:00:01Z"},
                  {"type":"gemini","id":"m1","content":"old","timestamp":"2026-01-01T00:00:02Z",
                   "tokens":{"input":5,"cached":2,"output":4,"total":12},
                   "toolCalls":[{"id":"cid","name":"write_file","status":"success",
                                 "args":{"file_path":"/work/out.md"},"timestamp":"2026-01-01T00:00:02Z"}]},
                  {"$patch":{"id":"m1","content":"updated"}}]
            p.write_text('\n'.join(map(json.dumps,rows)))
            self.assertTrue(gemini.matches_discovered(p,p.read_bytes()))
            s,=list(gemini.read_discovered(p,{}))
            t,=s["turns"]
            self.assertEqual(t["assistant_text"],"updated")
            self.assertEqual(t["usage"]["total_tokens"],12)
            self.assertEqual(t["steps"][0]["outcome"],"success")
            self.assertEqual(t["steps"][0]["write_paths"],["/work/out.md"])
            rows[0]["kind"]="subagent"
            p.write_text('\n'.join(map(json.dumps,rows)))
            self.assertEqual(list(gemini.read_discovered(p,{})),[])
