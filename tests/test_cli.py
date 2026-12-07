import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "else-human-bench"


class RunCli(unittest.TestCase):
    def test_portable_full_entry_uses_current_directory_and_prints_the_summary_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            home.mkdir()
            source = root / "personal-export.json"
            source.write_text(json.dumps({"messages": [
                {"role":"user","content":"hello","timestamp":"2026-02-01T10:00:00Z"}]}))
            # The portable launcher embeds the normal CLI outside the output directory.
            code = "import runpy,sys; runpy.run_path(sys.argv[1])['main'](sys.argv[2:], portable=True)"
            run = subprocess.run([sys.executable,"-c",code,str(CLI),"--offline",
                                  "--home",str(home),"--source",str(source)], cwd=root,
                                 env={**os.environ,"PYTHONPATH":str(CLI.parent),"XDG_CACHE_HOME":str(root/"cache")},
                                 capture_output=True,check=True)
            card = root / "outputs/local/card_summary.json"
            self.assertIn(str(card.resolve()),run.stdout.decode())
            self.assertEqual(json.loads(card.read_bytes())["使用规模"]["与助手的会话数"],1)

    def test_source_report_distinguishes_session_sources_from_failed_read_attempts(self):
        from pipeline.validate import source_report
        coverage = {
            "measurement":{
                "dated_sessions_in_window_by_client":{"codex":4},"dated_sessions_outside_window_by_client":{},
                "undated_transcripts_by_client":{},"unverified_owner_transcripts_by_client":{},
                "sessions_without_visible_text":0,"sessions_without_visible_tools":3,
                "codex_retained_source_formats":{"rollout":1,"sqlite_history":3}},
            "codex":{"rollout_read_errors":{"header":{"zst":{"decoder_unavailable":3}},
                                             "body":{"zst":{"decoder_unavailable":2,"io_error":1}}}},
            "discovery":{"files_probed":0,"unresolved_candidates":0}}
        text = source_report(coverage)
        self.assertIn("1 场直接读取原始日志，3 场从 SQLite 历史投影读取",text)
        self.assertIn("缺少 zstd 解码器 5 次",text)
        self.assertIn("其他读取错误 1 次",text)

    def test_frozen_input_produces_identical_files_and_source_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            log = home / ".claude/projects/example/one.jsonl"
            log.parent.mkdir(parents=True)
            log.write_text(json.dumps({"type":"user","uuid":"u","timestamp":"2026-01-01T00:00:00Z",
                                       "message":{"content":"just a question"}}) + "\n")
            before = log.read_bytes()
            outputs = []
            for seed in ("17","93"):
                out = root / seed
                subprocess.run([sys.executable, str(CLI),"--offline","--home",str(home),"--output",str(out)],
                               check=True, capture_output=True, env={**os.environ,"PYTHONHASHSEED":seed, "XDG_CACHE_HOME": str(root/"cache")})
                outputs.append(out)
                manifest = json.loads((out/"manifest.json").read_text())
                for name, declared in manifest["files"].items():
                    data = (out/name).read_bytes()
                    assert hashlib.sha256(data).hexdigest() == declared["sha256"]
                card = json.loads((out/"card_summary.json").read_text())
                self.assertEqual(list(card), ["报告", "使用规模", "指令与执行", "项目与文件", "并行工作", "积累与复用"])
                self.assertIn("claude_code", card["指令与执行"]["未纳入运行计步的客户端"]["已读到会话，缺少可核实的运行边界"])
                self.assertEqual(card["使用规模"]["与助手的会话数"],1)
                self.assertEqual(card["使用规模"]["实际观测首末日期"], ["2026-01-01", "2026-01-01"])
                self.assertEqual(card["使用规模"]["M 统计口径版本"], manifest["metrics_revision"])
                self.assertEqual(card["使用规模"]["L1 解析口径版本"], manifest["l1_revision"])
                canonical = json.loads((out/"canonical_sessions.jsonl").read_bytes())
                self.assertEqual(canonical["source_home"], str(home.resolve()))
                self.assertNotIn(str(home.resolve()), json.dumps(card, ensure_ascii=False))
                self.assertEqual(card["使用规模"]["工具使用会话数"]["确认使用"],0)
                self.assertEqual(sum(card["使用规模"]["工具使用会话数"].values()),1)
                report = json.loads((out/"coverage_report.json").read_text())
                self.assertEqual(report["codex"]["status"],"missing")
                self.assertFalse(report["kimi_code"]["available"])
            self.assertEqual((outputs[0]/"manifest.json").read_bytes(),(outputs[1]/"manifest.json").read_bytes())
            self.assertEqual(log.read_bytes(),before)
            self.assertEqual([p.name for p in log.parent.iterdir()], ["one.jsonl"])

    def test_price_snapshot_uses_observed_model_in_raw_data_and_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            log = home / ".claude/projects/example/one.jsonl"
            log.parent.mkdir(parents=True)
            rows = [
                {"type": "user", "uuid": "u", "timestamp": "2026-06-01T00:00:00Z",
                 "message": {"content": "example"}},
                {"type": "assistant", "uuid": "r", "timestamp": "2026-06-01T00:00:01Z",
                 "message": {"id": "m", "model": "any-model", "content": "ok",
                             "usage": {"input_tokens": 1_000_000, "cache_read_input_tokens": 0,
                                       "cache_creation_input_tokens": 0, "output_tokens": 0}}},
            ]
            log.write_text("".join(json.dumps(row) + "\n" for row in rows))
            config = {"as_of": "2026-01-01", "currency": "USD", "unit": "USD_per_native_token",
                      "models": {"example/a": {"pricing": {"prompt":"0.000003", "completion":"0.000001"}}},
                      "aliases": {"any-model":"example/a"}}
            scenario = root / "model-prices.json"
            scenario.write_text(json.dumps(config))
            out = root / "report"
            # No third-party tokenizer or model library is installed in this execution path.
            subprocess.run([sys.executable, "-S", str(CLI), "--home", str(home), "--output", str(out),
                            "--pricing", str(scenario)], check=True, capture_output=True)
            scope = json.loads((out / "card_summary.json").read_bytes())["使用规模"]
            self.assertEqual(scope["已定价部分估算金额（美元）"], 3)
            result = json.loads((out / "raw_telemetry.json").read_bytes())["M1"]["token_usage"]
            model, = result["by_model"]
            self.assertEqual(model["model_id"], "example/a")
            self.assertEqual(model["priced_tokens"], 1_000_000)
            self.assertEqual(result["total"]["unpriced_tokens"], 0)
            self.assertEqual(result["total"]["total_tokens"], 1_000_000)
            self.assertEqual(result["pricing_catalog"]["as_of"], "2026-01-01")

    def test_default_cli_prices_the_request_at_its_historical_native_standard_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "home/.claude/projects/benchmark/one.jsonl"
            source.parent.mkdir(parents=True)
            rows = [
                {"type":"user", "uuid":"u", "timestamp":"2026-05-29T09:00:00Z", "message":{"content":"task"}},
                {"type":"assistant", "uuid":"a", "timestamp":"2026-05-29T09:01:00Z",
                 "message":{"id":"m", "model":"claude-opus-4-8", "content":"done",
                            "usage":{"input_tokens":1000000,"cache_read_input_tokens":0,
                                     "cache_creation_input_tokens":0,"output_tokens":0}}},
            ]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            out = root / "report"
            subprocess.run([sys.executable,str(CLI),"--offline","--home",str(root/"home"),"--output",str(out)],
                           check=True,capture_output=True,env={**os.environ,"XDG_CACHE_HOME":str(root/"cache")})
            m1 = json.loads((out/"raw_telemetry.json").read_bytes())["M1"]
            self.assertEqual(m1["priced_subtotal_usd"],5.0)
            self.assertEqual(m1["token_usage"]["pricing_catalog"]["method"],"native-api-historical-usd-v1")
            self.assertIn("原厂",json.loads((out/"card_summary.json").read_bytes())["使用规模"]["计价口径"])

    def test_refuses_outputs_under_input_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            out = home/".codex/sessions/results"
            p = subprocess.run([sys.executable, str(CLI),"--home",str(home),"--output",str(out)],capture_output=True)
            self.assertNotEqual(p.returncode,0)
            self.assertFalse(out.exists())
