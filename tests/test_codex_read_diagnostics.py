import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from parsers import codex
from tests.test_codex import event, message


SID = "13b34cab-7cd3-442e-ab30-10940e081e67"


class CodexReadDiagnostics(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root/"sessions").mkdir()
        with closing(sqlite3.connect(self.root/"state_5.sqlite")) as db:
            db.execute("CREATE TABLE threads (id, source, cwd)")
            db.execute("INSERT INTO threads VALUES (?, 'vscode', '/work')", (SID,))
            db.commit()
        with closing(sqlite3.connect(self.root/"thread_history_1.sqlite")) as db:
            db.execute("CREATE TABLE thread_items (thread_id, item_type, item_json, rollout_ordinal, created_at_ms)")
            db.execute("INSERT INTO thread_items VALUES (?, 'userMessage', ?, 0, 1767225600000)",
                       (SID, '{"type":"userMessage","id":"u","content":[{"type":"text","text":"task"}]}'))
            db.commit()

    def check_fallback(self, fmt, reason):
        before = sorted(p.name for p in self.root.iterdir())
        audit = {}
        session, = codex.parse_root(self.root, audit)
        self.assertEqual(session["source_format"], "sqlite_history")
        self.assertEqual(audit["rollout_read_errors"],
                         {stage:{fmt:{reason:1}} for stage in ("header","body")})
        self.assertEqual(audit["warnings"]["unreadable_rollout_header"], 1)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), before)
        return audit

    def partial_sources(self, wire, projected):
        path = self.root/"sessions"/f"{SID}.jsonl"
        rows = [event(0, "session_meta", {"id": SID}), *wire]
        path.write_text("".join((json.dumps(r) if isinstance(r, dict) else r)+"\n" for r in rows))
        with closing(sqlite3.connect(self.root/"thread_history_1.sqlite")) as db:
            db.execute("ALTER TABLE thread_items ADD COLUMN turn_id")
            db.execute("UPDATE thread_items SET turn_id='r1'")
            for i,(when,run,item) in enumerate(projected,1):
                db.execute("INSERT INTO thread_items VALUES (?, ?, ?, ?, ?, ?)",
                           (SID,item["type"],json.dumps(item),i,1767225600000+when*1000,run))
            db.commit()
        audit = {}
        session, = codex.parse_root(self.root, audit)
        return session, audit

    def test_partial_rollout_recovers_distinct_native_submissions_and_context(self):
        follow = {"type":"userMessage","id":"u2","content":[{"type":"text","text":"task"}]}
        projected = [(3,"r1",follow), (6,"r2",dict(follow,id="u3")),
                     (7,"r2",{"type":"agentMessage","id":"a","text":"actual response"}),
                     (8,"r2",{"type":"commandExecution","id":"c","command":"true","status":"completed"})]
        usage = {"total_tokens":10}
        s, a = self.partial_sources([
            event(0,"turn_context",{"turn_id":"r1"}), event(1,"response_item",dict(message("task"),id="u")),
            "{bad json", event(2,"event_msg",{"type":"item_completed","turn_id":"unmatched-run",
                                              "item":{"type":"agentMessage","text":"unknown owner","id":"orphan"}}),
            event(4,"turn_context",{"turn_id":"r1"}), event(5,"response_item",dict(message("steered","assistant"),id="b")),
            event(9,"token_usage_record",{"turn_id":"r2","thread_token_usage":usage,"usage":usage}),
        ],projected)
        self.assertEqual(s["source_format"],"rollout_with_sqlite_history")
        self.assertEqual([t["user_message_id"] for t in s["turns"]],["u","u2","u3"])
        self.assertEqual([t["assistant_text"] for t in s["turns"]],["","","actual response"])
        self.assertEqual([m["id"] for m in s["unassigned_messages"]],["orphan","b"])
        self.assertEqual(s["unallocated_usage"]["total_tokens"],10)
        self.assertEqual(len(s["turns"][2]["steps"]),1)
        self.assertTrue(all(t["tool_history_status"]=="partial" for t in s["turns"]))
        self.assertEqual(s["turns"][1]["source_locator"]["table"],"thread_items")
        self.assertFalse(any(t.get("context_before_anchor") for t in s["turns"]))
        self.assertEqual(a["counts"]["partial_rollout_recovered_inputs"],2)
        self.assertEqual(a["counts"]["partial_rollout_already_observed_inputs"],1)

    def test_unscoped_wire_input_cannot_prove_sql_input_is_independent(self):
        s, a = self.partial_sources([event(1,"response_item",message("task")), "{bad json"], [])
        self.assertEqual(s["source_format"],"rollout")
        self.assertEqual(len(s["turns"]),1)
        self.assertEqual(a["counts"]["partial_rollout_inputs_with_unresolved_identity"],1)

    def test_io_error_after_a_valid_prefix_and_distinct_accepted_sql_turn(self):
        reader = codex._read_rollout
        def interrupted(path, conversation, problems):
            reader(path, conversation, problems)
            raise EOFError("truncated native stream")
        with patch.object(codex,"_read_rollout",side_effect=interrupted):
            s,a = self.partial_sources([
                event(0,"event_msg",{"type":"task_started","turn_id":"r1"}),
                event(1,"response_item",dict(message("task"),id="u")),
                event(2,"event_msg",{"type":"task_complete","turn_id":"r1"}),
            ],[(3,"r2",{"type":"userMessage","id":"u2","content":"missing from native stream"})])
        self.assertEqual([t["user_message_id"] for t in s["turns"]],["u","u2"])
        self.assertEqual([t["run_tool_history_status"] for t in s["turns"]],["partial","partial"])
        self.assertEqual(a["counts"]["partial_rollouts_checked_against_sqlite"],1)

    def test_damaged_row_does_not_lend_later_context_or_execution_to_the_last_user(self):
        s,_ = self.partial_sources([
            event(0,"turn_context",{"turn_id":"r1"}),event(1,"response_item",dict(message("task"),id="u")),
            "broken",event(2,"response_item",dict(message("unknown owner","assistant"),id="orphan")),
            event(3,"turn_context",{"turn_id":"r2"}),event(4,"response_item",dict(message("next"),id="next")),
        ],[])
        self.assertEqual(s["unassigned_messages"][0]["id"],"orphan")
        self.assertEqual(s["turns"][0]["assistant_text"],"")
        self.assertEqual(s["turns"][1]["context_before_anchor"]["status"],"unresolved_rollout_gap")

    def test_missing_projected_predecessor_breaks_context_and_does_not_duplicate_tool(self):
        s, _ = self.partial_sources([
            event(0,"turn_context",{"turn_id":"first"}),
            event(1,"response_item",dict(message("separate"),id="different")),
            "broken",event(2,"turn_context",{"turn_id":"r2"}),
            event(5,"response_item",{"type":"function_call","name":"exec_command","call_id":"c","arguments":"{}"}),
        ],[(3,"r2",{"type":"userMessage","id":"b","content":[{"type":"text","text":"resume"}]}),
           (4,"r2",{"type":"commandExecution","id":"c","command":"true"})])
        self.assertEqual([t["user_message_id"] for t in s["turns"]],["u","different","b"])
        self.assertEqual(s["turns"][2]["context_before_anchor"]["status"],"unresolved_projection_predecessor")
        self.assertEqual([x["call_id"] for x in s["turns"][2]["steps"]],["c"])

    def test_missing_decoder_is_distinguished_from_an_unreadable_file(self):
        (self.root/"sessions"/f"{SID}.jsonl.zst").write_bytes(b"not opened without a decoder")
        with patch.object(codex, "zstd", None), patch.object(codex.shutil, "which", return_value=None):
            audit = self.check_fallback("zst", "decoder_unavailable")
            self.assertEqual(audit["warnings"]["unreadable_rollout_OSError"], 1)

    def test_denied_plain_file_does_not_reveal_its_path_or_contents(self):
        (self.root/"sessions"/f"{SID}.jsonl").write_bytes(b"")
        with patch.object(codex,"_meta",side_effect=PermissionError("private path")), \
             patch.object(codex,"_read_rollout",side_effect=PermissionError("private path")):
            self.check_fallback("jsonl", "permission_denied")

    @unittest.skipUnless(codex.zstd, "requires the standard zstd decoder")
    def test_invalid_native_frame_has_own_reason(self):
        (self.root/"sessions"/f"{SID}.jsonl.zst").write_bytes(b"invalid compressed stream")
        self.check_fallback("zst", "invalid_compressed_data")

    def test_external_failure_at_eof_is_reported(self):
        (self.root/"sessions"/f"{SID}.jsonl.zst").write_bytes(b"sample")
        start = subprocess.Popen
        def failed(_argv, **kwargs):
            return start([sys.executable,"-c","import sys; sys.exit(3)"], **kwargs)
        with patch.object(codex,"zstd",None), patch.object(codex.shutil,"which",return_value="zstd"), \
             patch.object(codex.subprocess,"Popen",side_effect=failed):
            self.check_fallback("zst", "decoder_process_failed")

    def test_header_probe_can_close_a_working_decoder_early(self):
        path = self.root/"sessions"/f"{SID}.jsonl.zst"
        path.write_bytes(b"input")
        start = subprocess.Popen
        def header_then_wait(_argv, **kwargs):
            return start([sys.executable,"-c",
                          'import time;print(\'{"type":"session_meta","payload":{"id":"s"}}\',flush=True);time.sleep(2)'], **kwargs)
        with patch.object(codex,"zstd",None), patch.object(codex.shutil,"which",return_value="zstd"), \
             patch.object(codex.subprocess,"Popen",side_effect=header_then_wait):
            self.assertEqual(codex._meta(path), {"id":"s"})
