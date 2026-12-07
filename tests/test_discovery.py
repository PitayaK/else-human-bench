import json
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from parsers.registry import collect
from parsers._exports import chatgpt_sessions
from parsers._local_sqlite import read_database
from parsers._opencode import _tokens
from pipeline.source_records import mirrors


class Discovery(unittest.TestCase):
    def test_own_outputs_and_manifestless_bench_runs_are_pruned_with_explicit_override(self):
        from parsers import _discovery
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            desktop = home / "Desktop"
            outputs = desktop / "checkout" / "outputs"
            run = desktop / "exported-bench-run"
            other = desktop / "different-project" / "eval"
            separate_cache = desktop / "detached-cache"
            for folder in (outputs / "deep", run / "eval", run / "cache", separate_cache, other):
                folder.mkdir(parents=True)
            source = outputs / "deep" / "session.json"
            archived = run / "transcript.json"
            genuine = other / "session.json"
            cache_transcript = separate_cache / "session.json"
            for path in (source, archived, genuine, cache_transcript):
                path.write_text("{}")
            (run / "eval" / "score_report.json").write_text("{}")
            with sqlite3.connect(separate_cache / "canary-retry.sqlite") as db:
                db.execute("CREATE TABLE entries(stage_kind, manifest_sha256, prompt_sha256, target_key, payload_json)")
            db.close()
            (desktop / "semantic-test.sqlite").touch()
            def discover(extra=()):
                audit = {}
                files, _ = _discovery.candidates(home, extra, set(), home / "dest", audit)
                return set(files), audit["skipped_bench_output_trees"]
            with patch.object(_discovery, "REPOSITORY_OUTPUTS", outputs):
                files, reasons = discover()
                self.assertEqual(files, {genuine})
                self.assertEqual(reasons, {"repository_outputs": 1, "run_container": 1, "bench_artifacts": 1})
                for override in (source, outputs, outputs / "deep"):
                    self.assertIn(source, discover([override])[0])
                self.assertIn(archived, discover([run])[0])
                self.assertIn(cache_transcript, discover([separate_cache])[0])

    def test_default_scan_preserves_other_apps_semantic_database_and_explicit_transcript(self):
        from parsers import _discovery
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)/"home"
            regular = home/"Documents"/"other-app"
            outputs = home/"Desktop"/"bench"/"outputs"
            regular.mkdir(parents=True)
            outputs.mkdir(parents=True)
            db = sqlite3.connect(regular/"semantic_index.sqlite")
            try:
                db.execute("CREATE TABLE chunks(body TEXT)")
                db.commit()
            finally:
                db.close()
            (regular / "score_report.json").write_text("{}")
            (regular / "semantic-unfinished.sqlite").touch()
            for folder, sid in [(regular, "ordinary"), (outputs, "explicit")]:
                (folder/"conversation.json").write_text(json.dumps({
                    "client":"fixture", "session_id":sid, "messages":[
                        {"role":"user", "content":sid, "timestamp":"2026-01-01T00:00:00Z"}]}))
            with patch.object(_discovery, "REPOSITORY_OUTPUTS", outputs):
                ordinary, _ = collect(home, [], Path(tmp)/"destination")
                explicit, _ = collect(home, [outputs/"conversation.json"], Path(tmp)/"destination")
            self.assertEqual({r["turns"][0]["user_text"] for r in ordinary}, {"ordinary"})
            self.assertEqual({r["turns"][0]["user_text"] for r in explicit}, {"ordinary","explicit"})

    def test_unknown_client_relocated_export_unplaced_and_unknown_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            h=Path(tmp)/"home"
            folder=h/".never-registered"/"sessions"
            folder.mkdir(parents=True)
            dump={"client":"entirely-new","session_id":"x","messages":[
                {"role":"system","content":"instructions"},
                {"role":"user","content":"hello","timestamp":"2026-03-02T00:00:00Z"},
                {"role":"assistant","content":"response","timestamp":"2026-03-02T00:01:00Z"}]}
            (folder/"dat.unknown").write_text(json.dumps(dump))
            (folder/"mystery.blob").write_bytes(b"unrecognized")
            (folder/"date-missing.json").write_text(json.dumps({"messages":[
                {"role":"user","content":"untimed question"},{"role":"assistant","content":"later","create_time":1780000000}]}))
            extra=Path(tmp)/"other.data"
            extra.write_text(json.dumps(dump))
            rows,a=collect(h,[extra],Path(tmp)/"out")
            kept,decisions=mirrors(rows)
            self.assertEqual(len(kept),2)
            dated,=[x for x in kept if x.get("time_status")!="undated"]
            self.assertEqual(dated["client"],"entirely-new")
            self.assertEqual(dated["turns"][0]["assistant_text"],"response")
            self.assertEqual(next(x for x in kept if x.get("time_status")=="undated")["turns"][0]["timestamp"],None)
            self.assertTrue(any(x["path"].endswith("mystery.blob") for x in a["discovery"]["unresolved"]))
            self.assertEqual(decisions[0]["shared_turns"],1)

    def test_generic_sqlite_and_wal_only_message_without_writing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)/"home"; folder=home/".new-app"
            folder.mkdir(parents=True)
            dbfile=folder/"app.db"
            with sqlite3.connect(dbfile) as db:
                db.execute("pragma journal_mode=wal")
                db.execute("create table messages(id integer,chat_id text,role text,content text, timestamp text)")
                db.commit()
                db.execute("pragma wal_checkpoint(truncate)")
                db.executemany("insert into messages values(?,?,?,?,?)",[
                    (1,"x","user","u","2026-01-01T00:00:00Z"),(2,"x","assistant","a","2026-01-01T00:00:01Z")])
                db.commit()
                before={p.name:p.read_bytes() for p in folder.iterdir()}
                rows,coverage=collect(home,[],Path(tmp)/"out")
                after={p.name:p.read_bytes() for p in folder.iterdir()}
                self.assertEqual(before,after)
                self.assertEqual(rows[0]["turns"][0]["user_text"],"u")
                self.assertNotEqual(rows[0].get("ownership_status"),"unverified")
                self.assertEqual(coverage["discovery"]["sources_by_format"]["role_sqlite"],1)
            db.close()

    def test_colliding_short_ids_and_third_mirror(self):
        from parsers.common import make_turn
        def item(text,ts):
            turn=make_turn(ts,text)
            turn["user_message_id"]="1"
            return dict(client="example",session_id="1",started_at=ts,ended_at=ts,turns=[turn])
        a="2026-05-01T01:00:00+00:00"
        b="2026-05-02T01:00:00+00:00"
        result,_=mirrors([item("one",a),item("two",b),item("two",b)])
        self.assertEqual(len({s["session_id"] for s in result}),2)
        self.assertEqual(sorted(t["user_text"] for s in result for t in s["turns"]),["one","two"])

    def test_unsourced_role_examples_and_raw_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)/"home"
            dest=home/"sample-repo"
            dest.mkdir(parents=True)
            script=dest/"demo.json"
            script.write_text(json.dumps({"messages":[{"role":"user","content":"example","timestamp":"2026-01-01T00:00:00Z"}]}))
            rows,_=collect(home,[],Path(tmp)/"out")
            self.assertEqual(rows[0]["ownership_status"],"unverified")
            with self.assertRaises(ValueError):
                collect(home,[],dest)

    def test_native_chatgpt_recipient_call_does_not_assume_success(self):
        obj={"mapping":{
            "human":{"parent":None,"message":{"author":{"role":"user"},"content":{"parts":["search"]},"create_time":1780000000}},
            "invoke":{"parent":"human","message":{"author":{"role":"assistant"},"recipient":"browser.search","content":{"text":"query"},"create_time":1780000001}},
            "return":{"parent":"invoke","message":{"author":{"role":"tool","name":"browser.search"},"status":"finished_successfully","content":{"parts":["result"]},"create_time":1780000002}},
        }}
        session,=chatgpt_sessions(obj,Path("export.json"),{})
        step,=session["turns"][0]["steps"]
        self.assertEqual(step["tool_name"],"browser.search")
        self.assertEqual(step["outcome"],"unknown")
        self.assertTrue(step["ended_at"])

    def test_chatgpt_branch_ownership(self):
        def node(par,role,body,n):
            return {"parent":par,"message":{"author":{"role":role},"content":{"parts":[body]},"create_time":1770000000+n}}
        source={"id":"conversation", "mapping":{"a":node(None,"user","first",0),"b":node("a","assistant","v1",1),
            "c":node("a","assistant","v2",2),"d":node("b","user","next",3),"e":node("d","assistant","done",4)}}
        result,=chatgpt_sessions(source,Path("copy.json"),{})
        self.assertEqual([t["user_text"] for t in result["turns"]],["first","next"])
        self.assertEqual(result["turns"][1]["assistant_text"],"done")
        self.assertEqual(_tokens({"total":100,"input":40,"output":10,"reasoning":9,"cache":{"read":41,"write":0}})["output_tokens"],19)
