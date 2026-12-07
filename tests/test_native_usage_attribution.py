"""Usage must retain the actual model per native receipt even in multi-model human turns."""
import json
from contextlib import closing
import sqlite3
import tempfile
import unittest
from pathlib import Path

from parsers import _opencode, claude_code, kimi_code


class NativeUsageAttributionTests(unittest.TestCase):
    def test_claude_models_ttls_missing_and_streaming_message_ids(self):
        def assistant(mid, model, output, ttl):
            return {
                "type": "assistant", "timestamp": "2026-01-01T00:00:01Z",
                "message": {"id": mid, "model": model, "content": [],
                            "usage": {"input_tokens": 10, "cache_read_input_tokens": 20,
                                      "cache_creation_input_tokens": 8, "output_tokens": output,
                                      "cache_creation": {"ephemeral_5m_input_tokens": ttl[0],
                                                         "ephemeral_1h_input_tokens": ttl[1]}}},
            }

        transcript = [
            {"type": "user", "timestamp": "2026-01-01T00:00:00Z", "message": {"content": "go"}},
            assistant("A", "claude-model-a", 1, (3, 5)),
            assistant("A", None, 2, (3, 5)),  # final usage and model from same message identity
            assistant("B", "claude-model-b", 1, (2, 3)),  # inconsistent TTL components
            assistant("C", None, 1, (0, 8)),
            assistant("D", "claude-model-a", 1, (0, 8)),
            assistant("D", "claude-model-b", 1, (0, 8)),  # conflicting source identity
        ]
        audit = {}
        session = claude_code._parse_file(Path("test.jsonl"), audit, {}, set(), records=transcript)
        turn, = session["turns"]
        charges = turn["usage_by_message"]
        self.assertEqual(turn["usage"]["total_tokens"], 40+39+39+39)
        self.assertEqual([charges[k]["model_name"] for k in "ABCD"], ["claude-model-a", "claude-model-b", None, None])
        self.assertEqual(charges["A"]["cache_write_1h_tokens"], 5)
        self.assertEqual(charges["A"]["cache_write_5m_tokens"], 3)
        self.assertNotIn("cache_write_1h_tokens", charges["B"])
        self.assertEqual(audit["conflicting_models_for_message_id"], 1)

    def test_kimi_request_alias_match_and_unmatched_receipts(self):
        ts = "2026-01-01T00:00:01Z"
        counts = dict(inputOther=10, inputCacheRead=20, inputCacheCreation=3, output=4)
        def receipt(model):
            return dict(type="usage.record", time=ts, usage=counts, model=model)
        def request(model, alias, kind="loop"):
            return dict(type="llm.request", time=ts, model=model, modelAlias=alias, kind=kind, thinkingEffort="high")

        wire = [
            {"type":"turn.prompt","time":ts,"input":"go","origin":{"kind":"user"}},
            request("backend-a","account/profile-a"), receipt("account/profile-a"),
            request("backend-b","account/profile-b",kind="compaction"), receipt("account/profile-b"),
            request("never-attribute-this","some-other-alias"), receipt("raw-c"),
            receipt(None),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            turn, = kimi_code._parse_wire(root,root/"wire",{},events=wire,state={})["turns"]
        events = turn["usage_events"]
        self.assertEqual([e["model_name"] for e in events], ["backend-a","backend-b","raw-c",None])
        self.assertEqual([e["is_single_request"] for e in events], [True,True,False,False])
        self.assertEqual(events[0]["source_model_alias"],"account/profile-a")
        self.assertEqual(events[0]["thinking_effort"],"high")
        self.assertTrue(events[0]["request_timestamp"].startswith("2026-01-01T00:00:01"))
        self.assertNotIn("thinking_effort", events[2])
        self.assertNotIn("request_timestamp", events[2])
        self.assertEqual(sum(e["total_tokens"] for e in events), turn["usage"]["total_tokens"])

    def test_opencode_assistant_models_are_independent_of_user_and_last_assistant_model(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.executescript("""
                create table session(id, time_created, parent_id, directory);
                create table message(id, session_id, time_created, data);
                create table part(id, message_id, data);
                insert into session values ('s', 1767225600000, null, '/workspace');
                insert into part values ('p', 'u', '{"type":"text","text":"test"}');
            """)
            for i, (mid, data) in enumerate([
                ("u", {"role":"user", "model":{"modelID":"selected"}}),
                ("a", {"role":"assistant", "parentID":"u","modelID":"alpha","providerID":"provider"}),
                ("b", {"role":"assistant", "parentID":"u","modelID":"beta"}),
                ("c", {"role":"assistant", "parentID":"u"}),
            ]):
                if data["role"] == "assistant":
                    data["tokens"] = dict(input=10,output=3,reasoning=0,cache={"read":5,"write":0},total=18)
                db.execute("insert into message values (?,'s',?,?)",(mid,1767225600000+i,json.dumps(data)))
            session, = _opencode.sessions(db,Path("testing.db"),{})
            turn, = session["turns"]
        self.assertEqual([e["model_name"] for e in turn["usage_events"]],["alpha","beta",None])
        self.assertEqual(turn["usage_events"][0]["model_provider"],"provider")
        self.assertEqual(turn["usage"]["total_tokens"],54)


if __name__ == "__main__":
    unittest.main()
