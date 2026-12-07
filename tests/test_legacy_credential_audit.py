"""Offline auditing, historical integrity and diagnostics. Fixtures are entirely synthetic."""
from collections import Counter
from contextlib import closing, redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import zlib

from pipeline.cli_diagnostics import run_cli
from pipeline.evidence_store import FILENAME
from pipeline.redaction import redact_text
from scripts.audit_snapshot_credentials import main as audit_main
from semantic.context_builder import load_snapshot_sessions, SnapshotEvidence, _clip
from semantic.submission import audit_submission_privacy, build_and_save_submission
from semantic.llm_client import LLMBackend, LLMCallResult
from semantic.pipeline import evaluate_snapshot
from tests.semantic_fixtures import scripted_checks


class HistoricalBoundaryTests(unittest.TestCase):
    def test_offline_audit_is_counts_only_and_never_rewrites_legacy_bytes(self):
        token = "vcp_" + "Synth123" * 4
        password = "legacy-fixture-password"
        digest = hashlib.sha256(b"human choice").hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            canonical = {"client": "test", "session_id": digest, "turns": [
                {"event_id": digest, "user_text": token, "answer_parts": [{"DEPLOY_PASSWORD": password}]}
            ]}
            data = (json.dumps(canonical) + "\n").encode()
            (base / "canonical_sessions.jsonl").write_bytes(data)
            blob = json.dumps({"stderr": token}).encode()
            ref_sha = hashlib.sha256(blob).hexdigest()
            with closing(sqlite3.connect(base / FILENAME)) as db, db:
                db.execute("CREATE TABLE payloads(sha256 TEXT PRIMARY KEY, bytes INTEGER, compressed BLOB)")
                db.execute("INSERT INTO payloads VALUES(?,?,?)", (ref_sha, len(blob), zlib.compress(blob)))
            manifest = {"files": {"canonical_sessions.jsonl": {"sha256": hashlib.sha256(data).hexdigest()},
                                  FILENAME: {"sha256": hashlib.sha256((base / FILENAME).read_bytes()).hexdigest()}}}
            (base / "manifest.json").write_text(json.dumps(manifest))
            (base / "diagnostic.md").write_text("Authorization: Bearer " + password)
            before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in base.iterdir()}
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(audit_main([str(base)]), 0)
            self.assertEqual(json.loads(out.getvalue()), {"vercel_token": 2, "secret": 1, "bearer_token": 1})
            self.assertEqual(err.getvalue(), "")

            rows, _, source_id = load_snapshot_sessions(base)
            self.assertEqual(source_id, hashlib.sha256((base / "manifest.json").read_bytes()).hexdigest())
            self.assertEqual(rows[0]["session_id"], digest)
            self.assertEqual(rows[0]["turns"][0]["event_id"], digest)
            self.assertEqual(rows[0]["turns"][0]["user_text"], "[REDACTED:vercel_token]")
            self.assertNotIn(password, json.dumps(rows))
            fields = SnapshotEvidence(base)
            value = fields.compact_field({"result_ref": {"sha256": ref_sha, "bytes": len(blob)}}, "result")
            self.assertIn("[REDACTED:vercel_token]", value)
            self.assertNotIn(token, value)
            self.assertEqual(before, {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in base.iterdir()})

    def test_normal_semantic_pipeline_on_legacy_input_keeps_both_stages_and_report_clean(self):
        value = "vcp_" + "Fixture2048" * 3
        with tempfile.TemporaryDirectory() as tmp:
            snap, out = Path(tmp)/"snap", Path(tmp)/"out"
            snap.mkdir()
            record = {"client": "fixture", "session_id": "case", "turns": [{
                "event_id":"h1", "user_text": "请核对这一栏：" + value, "steps": [],
                "timestamp": "2026-06-04T11:11:11Z", "user_text_status": "present",
            }]}
            original = (json.dumps(record, ensure_ascii=False) + "\n").encode()
            (snap / "canonical_sessions.jsonl").write_bytes(original)
            (snap / "card_summary.json").write_text(json.dumps({"local_note":value}))
            (snap / "raw_telemetry.json").write_text(json.dumps({"M1": {}}))

            class Judge(LLMBackend):
                model_id = "local:synthetic"
                calls = []
                def _call_once(self, *, system_prompt, user_prompt, schema, schema_name):
                    self.calls.append((schema_name, user_prompt))
                    if schema_name == "l2_segmentation":
                        data = {"episodes": [{"stage":"S2", "u_start":1, "u_end":1, "is_sim":False,
                                "goal_summary":value, "events":[{"event_type":"framing_request",
                                "target":"这一栏", "turn_indices":[1], "evidence_note":value}]}]}
                    else:
                        data = scripted_checks(user_prompt)
                        for row in data["checks"]:
                            row["reason"] = value
                    return LLMCallResult(data, "fixture", self.model_id, 1)
            judge = Judge()
            bundle = evaluate_snapshot(snap, out, judge, workers=1)
            build_and_save_submission(out, snapshot_dir=snap, install_id_enabled=False)
            self.assertEqual([kind for kind,_ in judge.calls], ["l2_segmentation", "l3_judgement"])
            for _,prompt in judge.calls:
                self.assertIn("[REDACTED:vercel_token]", prompt)
                self.assertNotIn(value, prompt)
            self.assertEqual(bundle["score_report"]["composite"]["total_valid_checks"], 1)
            for path in out.iterdir():
                if path.is_file():
                    self.assertNotIn(value.encode(), path.read_bytes())
            self.assertEqual((snap / "canonical_sessions.jsonl").read_bytes(), original)

    def test_audit_fails_without_echoing_input_or_partial_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            value = "sk-proj-" + "Example9" * 5
            (base / "canonical_sessions.jsonl").write_text(json.dumps({"text": value}) + "\n" + value)
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(audit_main([str(base)]), 1)
            self.assertEqual(out.getvalue(), "")
            self.assertNotIn(value, err.getvalue())

    def test_error_output_and_anonymous_file_rejection_never_contain_values(self):
        value = "vcp_" + "Sample123" * 4
        def fail():
            raise ValueError("Bad credential: " + value)
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(run_cli(fail), 1)
        self.assertNotIn(value, err.getvalue())
        self.assertIn("[REDACTED:vercel_token]", err.getvalue())
        result = audit_submission_privacy({"unexpected": {"password": value}})
        self.assertTrue(result)
        self.assertNotIn(value, str(result))
        self.assertNotIn(value[:8], _clip("a" * 49 + " " + value + " " + "b" * 250, 150))

    def test_clean_inputs_and_existing_markers_are_idempotent(self):
        counts = Counter()
        message = "SHA-256 " + hashlib.sha256(b"example").hexdigest() + " Auth: [REDACTED:secret]"
        self.assertEqual(redact_text(message, counts), message)
        self.assertFalse(counts)
