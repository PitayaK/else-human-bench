import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_l2_inputs import audit


class PublishedInputs(unittest.TestCase):
    def test_metadata_and_missing_parent_remain_explicit_and_broken_paths_fail(self):
        s = {"client":"test", "session_id":"s", "turns":[
            {"event_id":"a", "user_message_id":"a", "user_text":"", "user_text_status":"metadata_only","steps":[]},
            {"event_id":"b", "user_message_id":"b", "user_text":"go", "parent_message_id":"missing","steps":[]}],
            "context_path":[{"event_id":"a","view_id":"a"},{"event_id":"b","view_id":"b"}]}
        with tempfile.TemporaryDirectory() as path:
            p=Path(path)
            def write():
                data=(json.dumps(s)+"\n").encode()
                (p/"canonical_sessions.jsonl").write_bytes(data)
                (p/"manifest.json").write_text(json.dumps({"schema_version":2,"files":{
                    "canonical_sessions.jsonl":{"sha256":hashlib.sha256(data).hexdigest()}}}))
            write()
            result=audit(p)
            self.assertTrue(result["mechanically_ready"])
            self.assertEqual(result["counts"]["retrievable_subjects"],2)
            self.assertEqual(result["counts"]["metadata_only"],1)
            self.assertEqual(result["counts"]["paths_with_unresolved_parent"],1)
            s["context_path"].pop()
            write()
            self.assertFalse(audit(p)["mechanically_ready"])
            (p/"canonical_sessions.jsonl").write_bytes(b"")
            with self.assertRaisesRegex(ValueError,"digest"):
                audit(p)
