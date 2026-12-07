"""Offline publication-boundary tests using generated credentials only."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

from parsers._local_sqlite import read_database
from pipeline.evidence_store import FILENAME, create_store, open_store, read_field

CLI = Path(__file__).resolve().parents[1] / "else-human-bench"


def artificial_token(letter):
    return "vcp_" + (letter + "0123456789") * 3


class SnapshotCredentialBoundary(unittest.TestCase):
    def test_truncated_summaries_never_preserve_secret_fragments(self):
        from parsers.common import make_step
        token = artificial_token("q")
        cmd = "echo " + "a" * 587 + " " + token
        step = make_step("Bash", {"command": cmd}, None, "/fixture")
        self.assertNotIn(token[:7], step["summary"])
        self.assertEqual(step["command_fingerprint"], hashlib.sha256(cmd.encode()).hexdigest())

    def test_large_structured_receipts_are_masked_before_compression_and_addressing(self):
        first, second = artificial_token("x"), artificial_token("y")
        opaque = "synthetic" + "Opaque" * 6
        checksum = "c4" * 32
        prefix = "observation " * 900
        def raw(value):
            return {"tool_name": "exec", "candidate_id": checksum, "result": prefix + value,
                    "arguments": {"EXAMPLE_API_KEY": opaque}, "answer_parts": [{"comment": value}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with create_store(path/FILENAME) as store:
                left, right = store.pack([raw(first), raw(second)])
                self.assertTrue(store.redaction_counts)
            self.assertEqual(left["result_ref"], right["result_ref"])
            self.assertEqual(left["candidate_id"], checksum)
            self.assertNotIn(opaque, json.dumps(left))
            self.assertNotIn(first, json.dumps(left))
            with open_store(path) as db:
                value = read_field(left, "result", db)
                self.assertTrue(value.startswith(prefix))
                self.assertIn("[REDACTED:", value)
                self.assertNotIn(first, value)
                sha, size, compressed = db.execute("SELECT sha256, bytes, compressed FROM payloads").fetchone()
                blob = zlib.decompress(compressed)
                self.assertEqual(hashlib.sha256(blob).hexdigest(), sha)
                self.assertEqual(size, len(blob))
                self.assertEqual(hashlib.sha256(blob).hexdigest(), left["result_ref"]["sha256"])
                self.assertEqual(len(blob), left["result_ref"]["bytes"])
                self.assertNotIn(first.encode(), blob)
                self.assertNotIn(second.encode(), blob)
            self.assertNotIn(first.encode(), (path/FILENAME).read_bytes())

    def test_secret_valued_owner_ids_keep_forks_and_parent_message_links_distinct(self):
        from pipeline.context import branch_context
        from semantic.context_builder import load_snapshot_sessions
        from pipeline.redacted_identity import redact_record

        left, right = artificial_token("x"), artificial_token("y")
        parent_msg, child_msg = artificial_token("m"), artificial_token("n")
        def record(sid, mid, eid, *, parent=None):
            turn = {"event_id": eid, "user_message_id": mid, "timestamp": "2026-04-01T00:00:01Z",
                    "user_text": sid, "messages": [], "steps": [], "parent_status": "root",
                    "source_locator": {"session_id": sid, "message_id": mid}}
            if parent:
                turn.update(parent_message_id=parent_msg, parent_status="observed")
            return {"client": "fixture", "session_id": sid, "forked_from_id": parent,
                    "context_path": [{"event_id": x} for x in (["first", eid] if parent else [eid])],
                    "turns": [turn]}
        records = [record(left, parent_msg, "first"), record(right, child_msg, "next", parent=left)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with create_store(folder/FILENAME) as store:
                clean = store.pack(records)
            first, second = clean
            self.assertNotEqual(first["session_id"], second["session_id"])
            self.assertEqual(first["session_id"], second["forked_from_id"])
            self.assertEqual(first["turns"][0]["user_message_id"], second["turns"][0]["parent_message_id"])
            self.assertEqual(second["session_id"], second["turns"][0]["source_locator"]["session_id"])
            self.assertEqual(first["turns"][0]["user_text"], second["turns"][0]["user_text"])
            self.assertNotIn("~ref-", first["turns"][0]["user_text"])
            self.assertNotIn(left, json.dumps(clean))
            path = branch_context(clean, "fixture", second["session_id"], "next")
            self.assertEqual([row["event_id"] for row in path], ["first", "next"])
            metrics = redact_record({"by_session": {"fixture/" + left: 1, "fixture/" + right: 2}})
            self.assertEqual(metrics["by_session"]["fixture/" + first["session_id"]], 1)
            self.assertEqual(metrics["by_session"]["fixture/" + second["session_id"]], 2)
            # Loading an old snapshot (also via a header-only projection) has the same identity layout.
            legacy = folder / "canonical_sessions.jsonl"
            legacy.write_text("".join(json.dumps(s) + "\n" for s in records))
            original_digest = hashlib.sha256(legacy.read_bytes()).digest()
            loaded, _, _ = load_snapshot_sessions(folder)
            self.assertEqual(loaded, clean)
            headers, _, _ = load_snapshot_sessions(folder, project_session=lambda row: row["session_id"])
            self.assertEqual(headers, [first["session_id"], second["session_id"]])
            self.assertEqual(original_digest, hashlib.sha256(legacy.read_bytes()).digest())

    def test_cli_snapshots_keep_native_owners_and_verify_redacted_files(self):
        tokens = [artificial_token("a"), artificial_token("b")]
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            home = base/"home"
            source = home/".claude/projects/example"
            source.mkdir(parents=True)
            for i, token in enumerate(tokens):
                rows = [
                    {"type":"user", "uuid":f"u-{i}", "timestamp":"2026-06-05T00:00:00Z",
                     "message":{"role":"user","content":"use " + token}},
                    {"type":"assistant","uuid":f"a-{i}", "timestamp":"2026-06-05T00:01:00Z",
                     "message":{"role":"assistant","content":[{"type":"tool_use","name":"Bash",
                        "id":f"call-{i}","input":{"command":"echo " + token}}]}},
                    {"type":"user","uuid":f"r-{i}", "timestamp":"2026-06-05T00:02:00Z",
                     "message":{"role":"user","content":[{"type":"tool_result","tool_use_id":f"call-{i}",
                        "is_error":True, "content":"debug " * 2000 + token}]}},
                ]
                (source/f"sample{i}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            for folder, name, stamp in [
                (home/".synthetic/sessions", "unplaced", {}),
                (home/"Documents/loose", "unattributed", {"timestamp": "2026-06-05T00:00:00Z"}),
            ]:
                folder.mkdir(parents=True)
                (folder/"conversation.json").write_text(json.dumps({
                    "session_id": name, "messages": [{"role":"user", "content":tokens[0], **stamp},
                                                       {"role":"assistant", "content":tokens[1]}]}))
            unresolved = home / "Desktop" / ("conversation-" + tokens[0] + ".json")
            unresolved.parent.mkdir()
            unresolved.write_text("{}")
            env = {**os.environ, "XDG_CACHE_HOME": str(base/"price-cache")}
            for mode in ("--l1-only", "--offline"):
                with self.subTest(mode=mode):
                    out = base/mode[2:]
                    proc = subprocess.run([sys.executable,"-B",str(CLI), mode,"--home",str(home),"--output",str(out)],
                                          capture_output=True, env=env, check=True)
                    snapshot = [json.loads(line) for line in (out/"canonical_sessions.jsonl").read_text().splitlines()]
                    self.assertEqual(len(snapshot), 2)
                    self.assertIn("conversation-[REDACTED:", (out/"coverage_report.json").read_text())
                    for filename in ("unplaced_sessions.jsonl", "unattributed_sessions.jsonl"):
                        self.assertIn("[REDACTED:", (out/filename).read_text(), filename)
                    turns = [s["turns"][0] for s in snapshot]
                    self.assertEqual(turns[0]["user_text"], turns[1]["user_text"])
                    self.assertIn("[REDACTED:", turns[0]["user_text"])
                    self.assertNotEqual(turns[0]["event_id"], turns[1]["event_id"])
                    self.assertEqual({t["user_message_id"] for t in turns}, {"u-0","u-1"})
                    manifest = json.loads((out/"manifest.json").read_text())
                    for name, entry in manifest["files"].items():
                        data = (out/name).read_bytes()
                        self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])
                        self.assertEqual(len(data), entry["bytes"])
                    audit = json.loads((out/"l1_audit.json").read_text())
                    counts = audit["credential_redaction"]["session_field_occurrences_by_category"]
                    self.assertGreater(sum(row["count"] for row in counts), 0)
                    self.assertTrue(all(set(row) == {"category", "count"} for row in counts))
                    with open_store(out) as db:
                        blobs = [zlib.decompress(v) for (v,) in db.execute("select compressed from payloads")]
                    self.assertTrue(blobs)
                    for data in [proc.stdout, proc.stderr, *blobs, *(p.read_bytes() for p in out.iterdir() if p.is_file())]:
                        self.assertFalse(any(token.encode() in data for token in tokens))
            self.assertIn(tokens[0], (source/"sample0.jsonl").read_text())

    def test_parser_and_runtime_error_messages_never_echo_credential_arguments(self):
        token = artificial_token("z")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for args in (["--unknown", token], ["--source", str(root/token)]):
                proc = subprocess.run([sys.executable, "-B", str(CLI), "--l1-only", "--home", str(root),
                                       "--output", str(root / "output"), *args],
                                      capture_output=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertNotIn(token.encode(), proc.stderr + proc.stdout)
                self.assertIn(b"[REDACTED:", proc.stderr)
            proc = subprocess.run([sys.executable, "-B", str(CLI), "--home", str(root), "--output", str(root/token)],
                                  capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn(token.encode(), proc.stderr)
            self.assertFalse((root/token).exists())

    def test_eval_and_audit_argument_errors_use_the_shared_masked_parser(self):
        token = artificial_token("p")
        for script, args in [
            ("run_semantic_eval.py", ["--snapshot", "fixture", "--output", "other"]),
            ("subagent_bridge.py", ["preflight", "--snapshot", "fixture"]),
            ("audit_snapshot_credentials.py", ["fixture"]),
        ]:
            with self.subTest(script=script):
                proc = subprocess.run([sys.executable, "-B", str(CLI.parent/"scripts"/script),
                                       *args, "--unknown-option", token], capture_output=True)
                self.assertEqual(proc.returncode, 2)
                self.assertNotIn(token.encode(), proc.stderr)
                self.assertIn(b"[REDACTED:", proc.stderr)

    def test_wal_only_rows_are_read_in_memory_without_a_source_shm_or_spooled_copy(self):
        token = artificial_token("w")
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            db_path = base/"original.db"
            frozen = base/"frozen"
            frozen.mkdir()
            with closing(sqlite3.connect(db_path)) as source:
                source.execute("PRAGMA journal_mode=WAL")
                source.execute("CREATE TABLE fixture(value TEXT)")
                source.commit()
                source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                source.execute("INSERT INTO fixture VALUES (?)", (token,))
                source.commit()
                # A user-supplied frozen store can have a WAL and no SHM.
                for suffix in ("", "-wal"):
                    (frozen/("example.db" + suffix)).write_bytes((base/("original.db" + suffix)).read_bytes())
            before = {p.name: p.read_bytes() for p in frozen.iterdir()}
            with patch("tempfile.TemporaryDirectory", side_effect=AssertionError("raw disk copy")):
                audit = {}
                with read_database(frozen/"example.db", audit) as db:
                    self.assertEqual(db.execute("SELECT value FROM fixture").fetchone()[0], token)
                    self.assertEqual(db.execute("PRAGMA database_list").fetchone()[2], "")
                self.assertEqual(audit["wal_snapshots"], 1)
            self.assertEqual(before, {p.name: p.read_bytes() for p in frozen.iterdir()})


    def test_external_decoder_fallback_feeds_a_bounded_pipe(self):
        from parsers import _webcache
        spawn = subprocess.Popen
        def start(command, **kwargs):
            self.assertEqual(command, ["fixture-decoder", "-dqc", "--memory=256MB"])
            return spawn([sys.executable, "-I", "-c", "import sys;sys.stdout.buffer.write(sys.stdin.buffer.read())"],
                         **kwargs)
        with patch.object(_webcache, "LIMIT", 64), patch.object(_webcache.subprocess, "Popen", side_effect=start), \
                patch("tempfile.TemporaryFile", side_effect=AssertionError("spooled input")):
            self.assertEqual(_webcache._zstd_stream("fixture-decoder", b"small"), b"small")
            with self.assertRaisesRegex(ValueError, "oversize"):
                _webcache._zstd_stream("fixture-decoder", b"z" * 200000)
