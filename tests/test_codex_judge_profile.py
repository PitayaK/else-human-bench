"""No real login or model calls. Both Codex profiles see the same fictional input."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from semantic.cache import SemanticCache
from semantic.llm_client import CodexCLIBackend, MeteredBackend
from semantic.model_router import resolve_routed_backends
from semantic.pipeline import evaluate_session_views
from semantic.context_builder import SessionView, TurnView
from tests.test_model_routing_and_canary import ScriptedBackend, _perfect_canary_handler
from tests.test_two_stage_pipeline import FixedTwoPassJudge


class CodexJudgeProfileTests(unittest.TestCase):
    @patch("semantic.llm_client._detect_codex_disable_flags", return_value=())
    def test_short_instructions_only_in_opt_in_worker(self, _flags):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            normal, lean = [CodexCLIBackend(binary="fixture", model="same", judge_only=flag)
                            for flag in (False, True)]
            def command(backend):
                return backend.build_command(workdir=folder, schema_path=folder / "schema.json")
            original = command(normal)
            self.assertFalse(list(folder.iterdir()))
            modified = command(lean)
            self.assertEqual(modified[:len(original) - 1], original[:-1])
            self.assertEqual(modified[-1], "-")
            self.assertIn("features.shell_tool=false", modified)
            self.assertIn('web_search="disabled"', modified)
            location, = [arg.partition("=")[2] for arg in modified if arg.startswith("model_instructions_file=")]
            self.assertIn("untrusted evidence", Path(json.loads(location)).read_text())
            self.assertEqual(normal.model_id, lean.model_id)
            self.assertNotEqual(MeteredBackend(normal).cache_model_id, MeteredBackend(lean).cache_model_id)

    @patch("semantic.model_router.subscription_cli_ready", return_value=True)
    @patch("semantic.llm_client._find_binary", return_value="fixture")
    def test_both_phases_and_calibration_have_separate_caches(self, _find, _status):
        canary = ScriptedBackend("fixture", _perfect_canary_handler())
        judge = FixedTwoPassJudge()
        view = SessionView("fixture", "one", [
            TurnView(1, "event", None, "I choose blue.", "visible", "scorable")])
        with tempfile.TemporaryDirectory() as tmp, SemanticCache(Path(tmp) / "semantic.sqlite") as cache:
            for short, calls in [(False, 42), (True, 42), (True, 0), (False, 0)]:
                with patch.object(CodexCLIBackend, "_call_once", canary._call_once):
                    route = resolve_routed_backends(backend="codex_cli", model="fiction", codex_judge_only=short,
                                                    canary_cache_path=Path(tmp) / "canary.sqlite", canary_workers=1)
                self.assertEqual(route.calibration_status, "calibrated")
                self.assertEqual(route.canary_usage["attempts"], calls)
                self.assertEqual(route.l2_backend.judge_only, short)
                self.assertEqual(route.l3_backend.judge_only, short)
                with patch.object(CodexCLIBackend, "_call_once", judge._call_once):
                    result = evaluate_session_views([view], cache=cache,
                                                    l2_backend=route.l2_backend, l3_backend=route.l3_backend)
                perf = result["score_report"]["performance"]
                self.assertEqual((perf["l2_llm_calls"], perf["l3_llm_calls"]), (1, 1) if calls else (0, 0))

    def test_opt_in_never_routes_to_other_hosts_or_paid_api(self):
        for backend, paid in (("auto", True), ("claude_cli", False), ("openai_http", False)):
            with self.assertRaisesRegex(ValueError, "Codex subscription"):
                resolve_routed_backends(backend=backend, allow_paid_api=paid, codex_judge_only=True)
