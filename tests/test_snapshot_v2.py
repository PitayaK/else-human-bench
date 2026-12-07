import json
import tempfile
import unittest
from pathlib import Path
from parsers import antigravity
from parsers.common import make_turn, usage
from pipeline.evidence_store import FILENAME, create_store, open_store, read_field
from pipeline.inputs import prepare_sources

class PrivateSnapshot(unittest.TestCase):
    def test_frozen_home_locations_survive_removing_the_work_copy(self):
        home = Path("/frozen/home")
        event = {"source_locator":{"path":str(home / "logs/one"),"record":2}}
        turn = make_turn("2026-01-01T00:00:00+00:00","x")
        turn["execution_intervals"] = [event]
        s = dict(client="demo",session_id="s",turns=[turn],control_events=[event])
        rows, _, _ = prepare_sources([s],home)
        self.assertEqual(rows[0]["control_events"][0]["source_locator"]["path"],"~/logs/one")
        self.assertEqual(turn["execution_intervals"][0]["source_locator"]["record"],2)

    def test_external_payload_is_complete_deduplicated_and_verifiable(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            result = [{"type":"text", "text":"证据" * 23000 + "保留末尾"}]
            step = {"tool_name":"test", "arguments":{"a":1}, "result":result}
            with create_store(folder/FILENAME) as store:
                turn = store.pack({"steps":[step,step]})
                self.assertEqual(len(store.stored), 1)
            left,right = turn["steps"]
            self.assertEqual(left["result_ref"], right["result_ref"])
            self.assertNotIn("result", left)
            with open_store(folder) as db:
                self.assertEqual(read_field(left, "result", db),result)
                self.assertEqual(read_field(left, "arguments", db),{"a":1})
                with self.assertRaises(ValueError):
                    read_field({**left,"result_ref":{**left["result_ref"],"bytes":2}},"result",db)

    def test_mixed_dates_preserve_native_usage_scope(self):
        ts = "2026-01-01T00:00:00+00:00"
        t1, t2 = make_turn(None,"undated"), make_turn(ts,"dated")
        src = dict(client="demo",session_id="s",time_status="undated",turns=[t1,t2],usage=usage(3,0,0,1))
        dated,undated,unowned = prepare_sources([src],Path("/logical"))
        self.assertEqual([t["user_text"] for t in dated[0]["turns"]],["dated"])
        self.assertNotIn("usage",dated[0])
        self.assertEqual(undated[0]["time_unplaced_session_usage"]["usage"]["total_tokens"],4)
        self.assertEqual(undated[0]["turns"][0]["source_locator"]["source_turn_ordinal"],1)
        self.assertFalse(unowned)

    def test_antigravity_native_transcript_fixture(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/".gemini/antigravity-ide/brain/demo/.system_generated/logs"
            folder.mkdir(parents=True)
            src = [dict(step_index=0, type="USER_INPUT", source="USER_EXPLICIT",
                        created_at="2026-01-01T00:00:00Z",content="short",truncated_fields=["content"]),
                   dict(step_index=1,type="PLANNER_RESPONSE",source="MODEL",created_at="2026-01-01T00:00:03Z",
                        content="visible",thinking="internal")]
            compact = folder/"transcript.jsonl"
            compact.write_text("\n".join(map(json.dumps,src)))
            full = folder/"transcript_full.jsonl"
            full.write_text(json.dumps({**src[0],"content":"长"*2500,"truncated_fields":[]}))
            audit = {}
            s, = antigravity.parse(root,audit)
            t, = s["turns"]
            self.assertEqual(s["client"],"antigravity_ide")
            self.assertEqual(t["user_text"], "长"*2500)
            self.assertEqual(t["assistant_text"],"visible")
            self.assertNotIn("internal",json.dumps(s))
            self.assertEqual(len(audit["claimed_paths"]),2)
