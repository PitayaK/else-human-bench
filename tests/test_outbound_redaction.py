"""Offline wire, retry, error and checkpoint checks using entirely fictional credentials."""
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch
import urllib.error

from semantic.cache import SemanticCache
from semantic.canary import load_canary_suite
from semantic.context_builder import SessionView, TurnView
from semantic.l3_judge import build_candidate_checks, judge_episode
from semantic.llm_client import (AnthropicHTTPBackend, ClaudeCLIBackend, CodexCLIBackend, LLMBackend,
                                 LLMCallResult, LLMError, OpenAIHTTPBackend)
from tests.semantic_fixtures import scripted_checks
from semantic.subagent_bridge import (_binding, _l3_items, _read_shards, _retry_failed, _write_shards,
                                     export_canary_pack, export_l2_shards)


def token(tag):
    return "vcp_" + (tag + "Fixture91") * 4


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class OutboundRedactionTests(unittest.TestCase):
    def setUp(self):
        self.pasted = token("pasted")
        self.generated = token("generated")
        self.hex_id = "23ab" * 16
        self.schema = {"description": "example " + self.pasted, "type": "object"}
        self.args = dict(system_prompt="system " + self.pasted,
                         user_prompt="keep-left " + self.pasted + " keep-right " + self.hex_id,
                         schema=self.schema, schema_name="fixture")

    def assert_clean_text(self, data):
        self.assertNotIn(self.pasted, data)
        self.assertIn("[REDACTED:", data)

    def test_codex_stdin_schema_stdout_and_no_raw_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            observer = folder / "observer"
            evidence = folder / "captures.json"
            observer.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, sys\n"
                "a=sys.argv; root=pathlib.Path(a[a.index('-C')+1]); data=sys.stdin.read()\n"
                "schema=pathlib.Path(a[a.index('--output-schema')+1]).read_text()\n"
                "pathlib.Path(os.environ['FIXTURE_CAPTURE']).write_text(json.dumps([data,schema,a]))\n"
                "reply=json.dumps({'annotation':'vcp_'+('generatedFixture91'*4)})\n"
                "print(json.dumps({'type':'item.completed','item':{'type':'agent_message','text':reply}}))\n"
                "print(json.dumps({'type':'turn.completed','usage':{}}))\n")
            observer.chmod(0o700)
            backend = CodexCLIBackend(binary=str(observer))
            with patch.dict(os.environ, {"FIXTURE_CAPTURE": str(evidence)}), patch(
                    "semantic.llm_client._detect_codex_disable_flags", return_value=()):
                reply = backend.complete_json(**self.args, max_retries=1)
            prompt, schema, argv = read_json(evidence)
            self.assert_clean_text(prompt)
            self.assert_clean_text(schema)
            self.assertNotIn("-o", argv)
            self.assertNotIn("--output-last-message", argv)
            self.assertIn(self.hex_id, prompt)
            self.assertIn("keep-left", prompt)
            self.assertIn("keep-right", prompt)
            self.assertNotIn(self.generated, reply.data["annotation"])

    def test_codex_error_trace_contains_only_sanitized_provider_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "fake-cli"
            binary.write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                "sys.stdin.read()\n"
                "detail = 'x' * 270 + ' ' + 'vcp_' + ('generatedFixture91' * 4)\n"
                "print(json.dumps({'type':'turn.failed', 'error': {'message': detail}}), flush=True)\n")
            binary.chmod(0o700)
            be = CodexCLIBackend(binary=str(binary))
            with patch("semantic.llm_client._detect_codex_disable_flags", return_value=()):
                try:
                    be.complete_json(**self.args, max_retries=1)
                except LLMError as exc:
                    trace = "".join(traceback.format_exception(exc))
                else:
                    self.fail("Expected the mock CLI error")
            self.assertIn("codex exec error", trace)
            self.assertNotIn(self.generated[:14], trace)
            self.assertNotIn(self.pasted, trace)

    def test_claude_sanitizes_argv_stdin_and_feedback_on_every_retry(self):
        requests = []
        def run(argv, **kwargs):
            requests.append((kwargs["input"], argv[argv.index("--system-prompt") + 1],
                             argv[argv.index("--json-schema") + 1]))
            data = {"result": self.generated, "n": len(requests)}
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"structured_output": data}))
        def validator(data):
            self.assertNotIn(self.generated, data["result"])
            return ["recheck " + self.pasted] if data["n"] == 1 else []
        with patch("semantic.llm_client.subprocess.run", side_effect=run):
            reply = ClaudeCLIBackend(binary="claude").complete_json(**self.args, validator=validator, max_retries=2)
        self.assertEqual(reply.attempts, 2)
        for request in requests:
            for field in request:
                self.assert_clean_text(field)
        self.assertIn("recheck", requests[1][0])

    def test_http_bodies_scrubbed_and_live_transport_auth_remains_functional(self):
        auth = "fictional-transport-only-fixture"
        for backend in (OpenAIHTTPBackend(model="m", api_key=auth), AnthropicHTTPBackend(model="m", api_key=auth)):
            with self.subTest(backend=backend.backend_name):
                seen = []
                def urlopen(req, **kwargs):
                    seen.append(req)
                    if isinstance(backend, OpenAIHTTPBackend):
                        result = {"choices": [{"message": {"content": json.dumps({"note": self.generated})}}]}
                    else:
                        result = {"content": [{"type": "tool_use", "name": "fixture", "input": {"note": self.generated}}]}
                    return io.BytesIO(json.dumps(result).encode())
                with patch("semantic.llm_client.urllib.request.urlopen", side_effect=urlopen):
                    result = backend.complete_json(**self.args, max_retries=1)
                req, = seen
                body = req.data.decode()
                self.assert_clean_text(body)
                self.assertIn(self.hex_id, body)
                self.assertNotIn(auth, body)
                auth_headers = dict((k.lower(), v) for k, v in req.header_items())
                self.assertIn(auth, auth_headers.get("authorization", auth_headers.get("x-api-key", "")))
                self.assertNotIn(self.generated, result.data["note"])

    def test_plain_http_auth_key_echo_is_clean_in_success_errors_and_retry_feedback(self):
        # No provider prefix, header name, or assignment exists in the diagnostic string.
        auth = 'opaqueFixture"transport91'
        for backend in (OpenAIHTTPBackend(model="fixture", api_key=auth),
                        AnthropicHTTPBackend(model="fixture", api_key=auth)):
            calls = []
            def urlopen(req, **kwargs):
                body = json.loads(req.data)
                calls.append(body)
                self.assertNotIn(auth, repr(body))
                self.assertIn(auth, dict((k.lower(), v) for k, v in req.header_items()).get(
                    "authorization", req.get_header("X-api-key", "")))
                result = {"nested": [{auth: "server echoed " + auth}], "attempt": len(calls)}
                if isinstance(backend, OpenAIHTTPBackend):
                    payload = {"choices": [{"message": {"content": json.dumps(result)}}]}
                else:
                    payload = {"content": [{"type": "tool_use", "name": "fixture", "input": result}]}
                payload.update(model="label/" + auth, usage={"note": auth})
                return io.BytesIO(json.dumps(payload).encode())
            def validate(data):
                self.assertEqual(data["nested"], [{"[REDACTED:secret]": "server echoed [REDACTED:secret]"}])
                return ["not valid: " + auth] if data["attempt"] == 1 else []
            with self.subTest(backend=backend.backend_name), patch("semantic.llm_client.urllib.request.urlopen", side_effect=urlopen):
                result = backend.complete_json(**{**self.args, "user_prompt": "input " + auth}, validator=validate,
                                               max_retries=2)
                self.assertEqual(result.model, "label/[REDACTED:secret]")
                self.assertEqual(result.usage, {"note":"[REDACTED:secret]"})
                self.assertEqual(result.attempts, 2)
                self.assertFalse(any(auth in json.dumps(req, ensure_ascii=False) for req in calls))
            message = json.dumps({"description": "x" * 279 + auth})
            error = urllib.error.HTTPError("https://example.invalid", 403, "forbidden", {},
                                           io.BytesIO(message.encode()))
            with self.subTest(backend=backend.backend_name), patch(
                    "semantic.llm_client.urllib.request.urlopen", side_effect=error):
                with self.assertRaises(LLMError) as raised:
                    backend.complete_json(**self.args, max_retries=1)
                self.assertNotIn(auth[:8], str(raised.exception))
                self.assertIn("403", str(raised.exception))

    def test_error_trace_scrubs_before_excerpt_and_keeps_auth_out_of_body(self):
        auth = "fictional-transport-only-fixture"
        message = "denied " + auth + " " + "a" * 260 + " " + self.generated
        backend = OpenAIHTTPBackend(model="m", api_key=auth)
        with patch("semantic.llm_client.urllib.request.urlopen",
                   side_effect=urllib.error.HTTPError("https://example.invalid", 403, "forbidden", {},
                                                     io.BytesIO(message.encode()))):
            try:
                backend.complete_json(**self.args, max_retries=1)
            except LLMError as exc:
                trace = "".join(traceback.format_exception(exc))
            else:
                self.fail("Expected mock 403")
        for secret in (self.generated[:18], auth, self.pasted):
            self.assertNotIn(secret, trace)
        self.assertIn("HTTP 403", trace)

    def test_legacy_snapshot_shard_receipts_retry_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap, out = root / "snap", root / "out"
            snap.mkdir()
            (snap / "canonical_sessions.jsonl").write_text(json.dumps({
                "session_id": "example", "client": "fixture", "turns": [{"event_id": "t1", "user_text": "use " + self.pasted,
                 "user_text_status": "complete", "timestamp": "2026-01-16T01:00:00Z"}]}))
            manifest = export_l2_shards(snap, out, judge_model="fixture-model")
            shard, = manifest["shards"]
            packet = read_json(shard["input_path"])
            self.assert_clean_text(json.dumps(packet["items"]))
            item_id, = shard["item_ids"]
            Path(shard["output_path"]).write_text(json.dumps({"binding": packet["binding"],
                                                             "results": {item_id: {"note": self.generated}}}))
            items, results, issues = _read_shards(manifest)
            self.assertFalse(issues)
            self.assertNotIn(self.generated, json.dumps(results))
            receipt_path = Path(shard["output_path"])
            self.assertNotIn(self.generated, receipt_path.read_text())
            clean_state = receipt_path.stat()
            _read_shards(manifest)
            self.assertEqual(receipt_path.stat().st_mtime_ns, clean_state.st_mtime_ns)
            wrong = {"binding": {**packet["binding"], "run_id": "other"},
                     "results": {item_id: {"note": self.generated}}}
            receipt_path.write_text(json.dumps(wrong))
            original_wrong = receipt_path.read_bytes()
            self.assertFalse(_read_shards(manifest)[1])
            self.assertEqual(receipt_path.read_bytes(), original_wrong)
            retry, = _retry_failed(out / "l2_manifest.json", manifest,
                                   [{"item_id": item_id, "errors": ["feedback " + self.pasted]}], items)
            self.assert_clean_text(Path(retry["input_path"]).read_text())
            _read_shards(manifest)  # covers full content-addressed binding after the substitutions
            for stage in ("l2", "l3"):
                binding = _binding(stage, "fixture", self.hex_id, "fixture-run")
                item = {"item_id": "C1", "target_key": "fixture:example", "prompt": self.pasted,
                        "target": self.pasted}
                if stage == "l3":
                    item["candidates"] = [{"check_id": "D3-C2"}]
                direct, = _write_shards(root / stage, [item], binding, 38000, 1)
                clean, _, _ = _read_shards({"binding": binding, "shards": [direct]})
                self.assert_clean_text(json.dumps(clean))

    def test_both_gui_canary_stages_use_clean_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite, _ = load_canary_suite()
            suite["cases"] = suite["cases"][:1]
            suite["cases"][0]["branch_context"]["turns"][0]["user_text"] += " as an example: " + self.pasted
            fixture = root / "suite.json"
            fixture.write_text(json.dumps(suite, ensure_ascii=False))
            man = export_canary_pack(root / "out", judge_model="fixture", suite_path=fixture, canary_cache_path=None)
            for stage in ("l2", "l3"):
                shard, = man[stage + "_shards"]
                self.assert_clean_text(Path(shard["input_path"]).read_text())
                items, _, _ = _read_shards({"binding": man[stage + "_binding"], "shards": [shard]})
                self.assertTrue(items)

    def test_claude_stderr_cannot_leak_a_prefix_at_the_excerpt_boundary(self):
        head = "x" * 289 + " "
        completed = subprocess.CompletedProcess(["claude"], 2, stdout="", stderr=head + self.generated)
        with patch("semantic.llm_client.subprocess.run", return_value=completed):
            with self.assertRaises(LLMError) as ctx:
                ClaudeCLIBackend(binary="fixture").complete_json(**self.args, max_retries=1)
        self.assertNotIn(self.generated[:10], str(ctx.exception))
        self.assertIn("exited with 2", str(ctx.exception))

    def test_legacy_targets_masked_in_both_routes_keep_distinct_durable_ids(self):
        secrets = (self.pasted, self.generated)
        view = SessionView("fixture", "s", [TurnView(1, "event", None, " and ".join(secrets), "complete", "scorable")])
        ep = {"ep_uid": "fixture:s:1", "stage": "S4", "u_start": 1, "u_end": 1, "evidence_status": "scorable",
              "events": [{"event_type":"decision_fork", "target":secret, "turn_indices":[1], "evidence_note":secret}
                         for secret in secrets]}
        candidates = build_candidate_checks(view, ep)
        durable = {c["candidate_id"] for c in candidates}
        self.assertEqual(len(durable), 2)

        class OfflineJudge(LLMBackend):
            model_id = "fixture"
            def _call_once(self, **kwargs):
                self.prompt = kwargs["user_prompt"]
                return LLMCallResult(scripted_checks(self.prompt), "fixture", self.model_id, 1)
        judge = OfflineJudge()
        result = judge_episode(view, ep, judge, max_retries=1)
        self.assertEqual({row["candidate_id"] for row in result["checks"]}, durable)
        with tempfile.TemporaryDirectory() as tmp:
            sp, = _write_shards(Path(tmp), _l3_items(view, ep, candidates, ep["ep_uid"]),
                                _binding("l3", "fixture", self.hex_id, "run"), 38000, 1)
            shard = Path(sp["input_path"]).read_text()
        for secret in secrets:
            self.assertNotIn(secret, judge.prompt)
            self.assertNotIn(secret, shard)
            self.assertNotIn(secret, json.dumps(result))
        self.assertIn("C1", shard)
        self.assertIn("C2", shard)
        self.assertTrue(all(uid not in shard for uid in durable))

    def test_cache_writes_clean_data_and_metadata_and_reads_legacy_rows_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.sqlite"
            kw = dict(stage_kind="l3", manifest_sha256=self.hex_id, spec_version="test", judge_model="fixture",
                      prompt_sha256=self.hex_id, target_key=self.pasted)
            with SemanticCache(path) as cache:
                cache.put(**kw, payload={"reason": self.pasted, "candidate_id": self.hex_id},
                          meta={"error": self.generated})
                value, meta = cache.get(**kw)
                self.assert_clean_text(json.dumps(value))
                self.assertEqual(value["candidate_id"], self.hex_id)
                self.assertNotIn(self.generated, repr(meta))
            raw = path.read_bytes()
            self.assertNotIn(self.pasted.encode(), raw)
            self.assertNotIn(self.generated.encode(), raw)
            # Simulate a cache made before redaction. An in-memory read view must not rewrite the old row.
            with sqlite3.connect(path) as db:
                db.execute("DROP TABLE privacy_policy")
                db.execute("UPDATE entries SET target_key=?, payload_json=?", ("legacy", json.dumps({"reason": self.generated})))
            db.close()
            legacy_bytes, legacy_mtime = path.read_bytes(), path.stat().st_mtime_ns
            self.assertIn(self.generated.encode(), legacy_bytes)
            with SemanticCache(path) as cache:
                self.assertNotEqual(path, cache.path)
                value, _ = cache.get(**{**kw, "target_key": "legacy"})
                self.assertNotIn(self.generated, json.dumps(value))
                cache.put(**{**kw, "target_key":"fresh"}, payload={"new":"safe"})
                wal = Path(str(cache.path) + "-wal")
                self.assertTrue(wal.stat().st_size)
                # Inserting alongside an old row copies an entire dirty page into WAL.
                # The isolated writable database must never acquire these old page bytes.
                self.assertNotIn(self.generated.encode(), wal.read_bytes())
                self.assertNotIn(self.generated.encode(), cache.path.read_bytes())
                active = cache.path
            self.assertNotIn(self.generated.encode(), active.read_bytes())
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), (legacy_bytes, legacy_mtime))
            self.assertFalse(Path(str(path) + "-wal").exists())
            def reopen(_):
                with SemanticCache(path) as cache:
                    self.assertEqual(cache.get(**{**kw, "target_key":"fresh"})[0], {"new":"safe"})
                    return cache.path
            with ThreadPoolExecutor(4) as pool:
                self.assertEqual(set(pool.map(reopen, range(12))), {active})
            self.assertEqual(path.read_bytes(), legacy_bytes)
