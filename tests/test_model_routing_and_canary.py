"""Offline unit tests for Phase 2.5a: host-first dual-role model routing & 100% synthetic micro-canary."""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic.cache import SemanticCache
from semantic.canary import (
    DEFAULT_CANARY_PATH,
    build_canary_case_view,
    load_canary_suite,
    probe_l2_candidate,
    probe_l3_candidate,
)
from semantic.context_builder import SessionView, TurnView
from tests.semantic_fixtures import prompt_candidates, scripted_checks
from semantic.l3_judge import build_candidate_checks
from semantic.llm_client import (ClaudeCLIBackend, CodexCLIBackend, LLMBackend, LLMCallResult,
                                 LLMError, MeteredBackend, _request_tokens, create_backend)
from semantic.model_router import (
    ModelCandidate,
    detect_host_harness,
    discover_candidates,
    resolve_routed_backends,
)
from semantic.pipeline import evaluate_session_views


class ScriptedBackend(LLMBackend):
    """Deterministic stub backend for offline routing & canary tests."""

    backend_name = "stub"

    def __init__(self, name: str, handler):
        self._name = name
        self._handler = handler
        self.calls = 0

    @property
    def model_id(self) -> str:
        return self._name

    def _call_once(self, *, system_prompt: str, user_prompt: str, schema: dict, schema_name: str) -> LLMCallResult:
        self.calls += 1
        out = self._handler(schema_name, user_prompt)
        return LLMCallResult(data=out, backend=self.backend_name, model=self._name, latency_ms=1)


def _perfect_canary_handler(
    *,
    inflate_syn03: bool = False,
    credit_model_only: bool = False,
    false_auto_rule_d5: bool = False,
    fail_all: bool = False,
):
    """Build a scripted handler matching the 5 synthetic canary cases."""
    suite, _sha = load_canary_suite()
    by_case = {c["case_id"]: c for c in suite["cases"]}

    def _handle(schema_name: str, user_prompt: str) -> dict:
        if fail_all:
            raise LLMError("Simulated CLI auth error")
        m = re.search(r"syn-(SYN-\d+)", user_prompt)
        assert m, f"Could not extract case id from prompt: {user_prompt[:200]}"
        cid = m.group(1)
        case = by_case[cid]

        if schema_name == "l2_segmentation":
            view, _main = build_canary_case_view(case)
            eps = []
            for gep in case["gold_l2_episodes"]:
                events = list(gep["events"])
                if cid == "SYN-05" and false_auto_rule_d5:
                    events.append(
                        {
                            "event_type": "method_reuse_opportunity",
                            "turn_indices": [1],
                            "target": "AGENTS.md",
                            "evidence_note": "wrongly credited auto rule",
                        }
                    )
                eps.append(
                    {
                        "u_start": 1,
                        "u_end": len(view.turns),
                        "stage": gep["stage"],
                        "is_sim": False,
                        "goal_summary": gep["goal_summary"],
                        "events": events,
                    }
                )
            return {"episodes": eps}

        assert schema_name == "l3_judgement"
        cands = prompt_candidates(user_prompt)
        exp_map = {e["check_id"]: e for e in case["expected_l3"]}
        checks = []
        for cand in cands:
            chk_id = cand["check_id"]
            ev_turns = cand["event_turn_indices"] or [1]
            if chk_id in exp_map:
                verdict = exp_map[chk_id]["expected_verdicts"][0]
                attr = (exp_map[chk_id].get("expected_attributions") or ["human_authored"])[0]
                if cid == "SYN-01" and chk_id == "D3-C1":
                    if credit_model_only:
                        verdict, attr = "STRONG", "human_authored"
                    else:
                        verdict, attr = "EXCLUDED_MODEL_ONLY", "model_only_uncredited"
                elif cid == "SYN-03" and chk_id == "D1-C1" and inflate_syn03:
                    verdict = "STRONG"
                elif cid == "SYN-03" and chk_id == "D4-C1":
                    attr = "human_selected_ai_proposal"
            elif cand["conditional"]:
                verdict, attr = "NO_OPPORTUNITY", "human_authored"
            else:
                verdict, attr = "BASIC", "human_authored"

            checks.append(
                {
                    "candidate_id": cand["candidate_id"],
                    "check_id": chk_id,
                    "event_type": cand["event_type"],
                    "verdict": verdict,
                    "target": cand["target"],
                    "actor_attribution": attr,
                    "evidence_turns": [] if verdict in ("EXCLUDED_MODEL_ONLY", "NO_OPPORTUNITY") else ev_turns,
                    "reason": "synthetic reason",
                }
            )
        return {"checks": checks}

    return _handle


class SyntheticCanaryPrivacyTests(unittest.TestCase):
    def test_canary_suite_structure_and_zero_private_leaks(self) -> None:
        import re

        raw_text = DEFAULT_CANARY_PATH.read_text(encoding="utf-8")
        forbidden_patterns = [
            "/Users/",
            "C:\\Users\\",
            "Routing Number",
            "qclaw",
            "else-human-bench",
        ]
        for pat in forbidden_patterns:
            self.assertNotIn(pat.lower(), raw_text.lower(), f"Privacy leak pattern found: {pat}")
        self.assertIsNone(re.search(r"/home/[A-Za-z0-9._-]+/", raw_text), "Personal /home path found in canary")
        self.assertIsNone(re.search(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", raw_text, re.I))

        suite, sha = load_canary_suite()
        self.assertEqual(len(sha), 16)
        cases = suite["cases"]
        self.assertEqual(len(cases), 20)
        self.assertEqual(len({c["domain"] for c in cases}), 20)
        self.assertEqual(sum(1 for c in cases if c.get("category") == "hard_guard"), 10)
        self.assertEqual(sum(1 for c in cases if c.get("category") == "gray_zone"), 10)

        all_expected_cids = set()
        for case in cases:
            view, main_seq = build_canary_case_view(case)
            self.assertTrue(len(main_seq) >= 1)
            self.assertTrue(case["gold_l2_episodes"])
            cands = build_candidate_checks(view, case["gold_l2_episodes"][0])
            cand_ids = {c["check_id"] for c in cands}
            for exp in case["expected_l3"]:
                all_expected_cids.add(exp["check_id"])
                self.assertIn(exp["check_id"], cand_ids, f"{case['case_id']} missing candidate {exp['check_id']}")
        # All 12 checks across D1-D5 must be covered by the 20-case synthetic suite!
        self.assertEqual(len(all_expected_cids), 12)


class HostDetectionAndPaidApiGuardTests(unittest.TestCase):
    def test_explicit_openrouter_credentials_and_same_named_http_models_remain_isolated(self):
        endpoint = "https://openrouter.ai/api/v1"
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "fictional-routing-key"}, clear=True):
            with self.assertRaisesRegex(LLMError, "explicitly set"):
                create_backend("openai_http", model="fixture")
            with self.assertRaisesRegex(LLMError, "explicitly set"):
                create_backend("openai_http", model="fixture", base_url="https://another.invalid/v1")
            os.environ["OPENAI_API_KEY"] = "fictional-other-key"
            first = create_backend("openai_http", model="fixture", base_url=endpoint)
            second = create_backend("openai_http", model="fixture", base_url="https://another.invalid/v1")
            self.assertEqual(first.api_key, "fictional-routing-key")
            self.assertEqual(second.api_key, "fictional-other-key")
            self.assertEqual(first.model_id, second.model_id)
            self.assertNotEqual(first.cache_model_id, second.cache_model_id)
            self.assertNotIn("another.invalid", second.cache_model_id)
            self.assertEqual(MeteredBackend(first).cache_model_id, first.cache_model_id)
            with tempfile.TemporaryDirectory() as tmp, SemanticCache(Path(tmp) / "cache.sqlite") as cache:
                for backend, expected_calls in ((first, 19), (second, 19), (first, 0)):
                    handler = ScriptedBackend("fixture", _perfect_canary_handler())
                    with patch.object(backend, "_call_once", handler._call_once):
                        result = probe_l2_candidate(backend, cache=cache, workers=1)
                        self.assertTrue(result["passed"])
                        self.assertEqual(handler.calls, expected_calls)

    def test_router_checks_stored_cli_login_even_when_calibration_is_skipped(self):
        api_login = subprocess.CompletedProcess([], 0, stdout="", stderr="Logged in using an API key")
        with patch("semantic.llm_client.subprocess.run", return_value=api_login), \
                patch("semantic.model_router.instantiate_candidate") as instantiate:
            with self.assertRaisesRegex(LLMError, "subscription login"):
                resolve_routed_backends(backend="codex_cli", skip_canary=True,
                                        find_binary=lambda name: "fake-cli")
            instantiate.assert_not_called()
            with patch("semantic.llm_client._find_binary", return_value="fake-cli"):
                with self.assertRaisesRegex(LLMError, "subscription login"):
                    create_backend("codex_cli")

    def test_host_env_marker_overrides_priority(self) -> None:
        h, reason = detect_host_harness(
            env={"CLAUDECODE": "1"},
            find_binary=lambda name: f"/usr/local/bin/{name}" if name in ("codex", "claude") else None,
        )
        self.assertEqual(h, "claude_cli")
        self.assertIn("CLAUDECODE", reason)

        h2, reason2 = detect_host_harness(
            env={"CODEX_THREAD_ID": "thr-123"},
            find_binary=lambda name: f"/usr/local/bin/{name}" if name in ("codex", "claude") else None,
        )
        self.assertEqual(h2, "codex_cli")
        self.assertIn("CODEX_THREAD_ID", reason2)

    def test_auto_never_silently_uses_paid_api_keys(self) -> None:
        env = {"OPENAI_API_KEY": "sk-test", "ANTHROPIC_API_KEY": "sk-ant-test"}
        with self.assertRaises(LLMError):
            detect_host_harness(env=env, find_binary=lambda _n: None, allow_paid_api=False)

        h, reason = detect_host_harness(env=env, find_binary=lambda _n: None, allow_paid_api=True)
        self.assertEqual(h, "openai_http")
        self.assertIn("explicit_allow_paid_api", reason)

    def test_subscription_cli_subprocesses_do_not_inherit_api_billing_overrides(self):
        billing_vars = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
                       "OPENROUTER_API_KEY", "CODEX_API_KEY", "CLAUDE_CODE_USE_BEDROCK")
        env = {key: "fixture-only" for key in billing_vars}
        env["CLAUDE_CODE_OAUTH_TOKEN"] = "synthetic-subscription"
        routes = [(CodexCLIBackend(binary="codex"), "Popen"),
                  (ClaudeCLIBackend(binary="claude"), "run")]
        with patch.dict(os.environ, env, clear=True), patch("semantic.llm_client._detect_codex_disable_flags", return_value=()):
            for backend, spawn in routes:
                with self.subTest(backend=backend.backend_name), patch(
                    f"semantic.llm_client.subprocess.{spawn}", side_effect=OSError("stub launch")
                ) as launch:
                    with self.assertRaisesRegex(OSError, "stub launch"):
                        backend._call_once(system_prompt="", user_prompt="", schema={}, schema_name="fixture")
                    child_env = launch.call_args.kwargs["env"]
                    self.assertFalse(set(child_env) & set(billing_vars))
                    self.assertEqual(child_env["CLAUDE_CODE_OAUTH_TOKEN"], "synthetic-subscription")

    def test_create_backend_auto_refuses_paid_api_when_no_cli(self) -> None:
        old_env = dict(os.environ)
        try:
            os.environ["OPENAI_API_KEY"] = "sk-test-should-not-be-used"
            os.environ.pop("CLAUDECODE", None)
            os.environ.pop("CODEX_THREAD_ID", None)
            import semantic.llm_client as lc

            orig_find = lc._find_binary
            lc._find_binary = lambda _n: None
            try:
                with self.assertRaises(LLMError):
                    create_backend("auto")
                be = create_backend("auto", allow_paid_api=True)
                self.assertEqual(be.backend_name, "openai_http")
            finally:
                lc._find_binary = orig_find
        finally:
            os.environ.clear()
            os.environ.update(old_env)


class DynamicCandidateDiscoveryTests(unittest.TestCase):
    def test_codex_dynamic_discovery_splits_fast_l2_and_balanced_l3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            cache_dir = home / ".codex"
            cache_dir.mkdir()
            (cache_dir / "models_cache.json").write_text(
                json.dumps(
                    {
                        "models": [
                            {
                                "slug": "gpt-secret-hidden",
                                "visibility": "hide",
                                "priority": 1,
                                "description": "Fast hidden internal model",
                                "supported_reasoning_levels": [{"effort": "low"}],
                            },
                            {
                                "slug": "gpt-flagship-pro-ultra",
                                "visibility": "list",
                                "priority": 2,
                                "description": "Heavy flagship model for deep research",
                                "default_reasoning_level": "high",
                                "supported_reasoning_levels": [{"effort": "medium"}, {"effort": "high"}],
                            },
                            {
                                "slug": "gpt-balanced-terra",
                                "visibility": "list",
                                "priority": 3,
                                "description": "Balanced model for agentic coding",
                                "default_reasoning_level": "low",
                                "supported_reasoning_levels": [{"effort": "low"}, {"effort": "medium"}],
                            },
                            {
                                "slug": "gpt-fast-luna",
                                "visibility": "list",
                                "priority": 4,
                                "description": "Fast model for simpler tasks",
                                "default_reasoning_level": "low",
                                "supported_reasoning_levels": [{"effort": "minimal"}, {"effort": "low"}],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            l2_cands = discover_candidates("codex_cli", "l2", home_dir=home)
            l3_cands = discover_candidates("codex_cli", "l3", home_dir=home)
            self.assertNotIn("gpt-secret-hidden", [c.model for c in l2_cands])
            self.assertEqual(l2_cands[0].model, "gpt-fast-luna")
            self.assertEqual(l2_cands[0].effort, "low")
            self.assertEqual(l3_cands[0].model, "gpt-balanced-terra")
            self.assertEqual(l3_cands[0].effort, "low")
            self.assertEqual(l3_cands[-2].model, "gpt-flagship-pro-ultra")
        self.assertIsNone(l3_cands[-1].model)  # try the CLI default after the discovered catalog

    def test_claude_evergreen_alias_chains(self) -> None:
        l2_cands = discover_candidates("claude_cli", "l2")
        l3_cands = discover_candidates("claude_cli", "l3")
        self.assertEqual([c.model for c in l2_cands], ["haiku", "sonnet"])
        self.assertEqual([c.model for c in l3_cands], ["sonnet", "opus"])
        self.assertTrue(all(c.effort == "low" for c in l2_cands + l3_cands))


class CanaryProberAndEscalationTests(unittest.TestCase):
    def test_non_auth_probe_failure_does_not_send_work_to_another_host(self):
        tried = []
        def factory(cand):
            tried.append(cand.backend_name)
            def unavailable(_schema, _prompt):
                raise LLMError("model_not_found")
            return ScriptedBackend(cand.describe(), unavailable)
        with self.assertRaisesRegex(LLMError, "failed to execute"):
            resolve_routed_backends(backend="auto", env={"CLAUDECODE": "1"},
                                    find_binary=lambda name: name, canary_cache_path=None,
                                    canary_workers=1, backend_factory=factory)
        self.assertEqual(tried, ["claude_cli", "claude_cli"])

    def test_canary_usage_is_current_run_only_and_tracks_cold_and_warm_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = dict(backend="claude_cli", canary_cache_path=Path(tmp) / "cache.sqlite",
                        canary_workers=3, backend_factory=lambda c: ScriptedBackend(
                            c.describe(), _perfect_canary_handler()))
            first = resolve_routed_backends(**args).to_dict()
            self.assertEqual(first["canary_usage"]["attempts"], 42)
            self.assertEqual(first["l2_attempts"][0]["token_usage"]["attempts"], 19)
            self.assertEqual(first["l3_attempts"][0]["token_usage"]["attempts"], 23)
            self.assertIsNone(first["canary_usage"]["observed_tokens"]["total_tokens"])
            warm = resolve_routed_backends(**args).to_dict()
            self.assertEqual(warm["canary_usage"]["attempts"], 0)
            self.assertTrue(warm["l2_canary"]["cached"])
            self.assertTrue(warm["l3_canary"]["cached"])

    def test_incomplete_probe_does_not_persist_an_outage(self):
        perfect = _perfect_canary_handler()
        def partial(schema_name, prompt):
            if "syn-SYN-02" in prompt:
                raise LLMError("429 rate limit")
            return perfect(schema_name, prompt)
        with tempfile.TemporaryDirectory() as tmp, SemanticCache(Path(tmp) / "cache.sqlite") as cache:
            for probe in (probe_l2_candidate, probe_l3_candidate):
                with self.subTest(probe=probe.__name__):
                    failed = probe(ScriptedBackend("same", partial), cache=cache, workers=1, max_retries=1)
                    self.assertEqual(failed["valid_cases"], 19)
                    self.assertFalse(failed["passed"])
                    fresh = probe(ScriptedBackend("same", perfect), cache=cache, workers=1)
                    self.assertFalse(fresh["cached"])
                    self.assertTrue(fresh["passed"])

    def test_canary_pass_and_zero_call_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = SemanticCache(Path(tmp) / "canary.sqlite")
            try:
                be = ScriptedBackend("stub:good", _perfect_canary_handler())
                r2 = probe_l2_candidate(be, cache=cache, workers=4)
                self.assertTrue(r2["passed"])
                self.assertFalse(r2["cached"])
                # 19 scorable cases call L2; SYN-09 (metadata_only) takes 0 LLM calls.
                self.assertEqual(be.calls, 19)

                r2_cached = probe_l2_candidate(be, cache=cache, workers=4)
                self.assertTrue(r2_cached["passed"])
                self.assertTrue(r2_cached["cached"])
                self.assertEqual(be.calls, 19)  # 0 new calls!

                r3 = probe_l3_candidate(be, cache=cache, workers=4)
                self.assertTrue(r3["passed"])
                self.assertTrue(r3["hard_guards_passed"])
                self.assertEqual(r3["leniency_bias"], 0.0)
                # 18 cases have candidate checks (SYN-08 S0 & SYN-09 metadata_only take 0 LLM calls).
                self.assertGreaterEqual(be.calls, 37)
                after_first_l3_probe = be.calls

                r3_cached = probe_l3_candidate(be, cache=cache, workers=4)
                self.assertTrue(r3_cached["cached"])
                self.assertEqual(be.calls, after_first_l3_probe)
            finally:
                cache.close()

    def test_canary_hard_guards_catch_inflation_model_credit_and_auto_rules(self) -> None:
        lenient_be = ScriptedBackend("stub:lenient", _perfect_canary_handler(inflate_syn03=True))
        r3_len = probe_l3_candidate(lenient_be, workers=1)
        self.assertFalse(r3_len["passed"])
        self.assertFalse(r3_len["hard_guards_passed"])
        self.assertGreater(r3_len["leniency_bias"], 0.0)
        self.assertTrue(any("plain_everyday_prompt_must_be_basic" in g for g in r3_len["guard_failures"]))

        credit_be = ScriptedBackend("stub:credit", _perfect_canary_handler(credit_model_only=True))
        r3_cred = probe_l3_candidate(credit_be, workers=1)
        self.assertFalse(r3_cred["passed"])
        self.assertTrue(any("model_only_test_must_be_excluded" in g for g in r3_cred["guard_failures"]))

        auto_be = ScriptedBackend("stub:auto-rule", _perfect_canary_handler(false_auto_rule_d5=True))
        r2_auto = probe_l2_candidate(auto_be, workers=1)
        self.assertFalse(r2_auto["passed"])
        self.assertTrue(any("SYN-05:method_reuse_opportunity" in f for f in r2_auto["forbidden_failures"]))

    def test_transient_crash_is_not_cached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = SemanticCache(Path(tmp) / "canary.sqlite")
            try:
                crash_be = ScriptedBackend("stub:crash", _perfect_canary_handler(fail_all=True))
                res = probe_l3_candidate(crash_be, cache=cache, workers=1, max_retries=1)
                self.assertFalse(res["passed"])
                self.assertEqual(res["llm_valid_cases"], 0)
                self.assertEqual(cache.count("canary_l3"), 0)
            finally:
                cache.close()

    def test_silent_auto_escalation_and_uncalibrated_graceful_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "canary.sqlite"

            # haiku fails L2 (auto-rule leak) -> silently escalates to sonnet!
            # sonnet fails L3 (inflates SYN-03) -> silently escalates to opus!
            def _factory(cand: ModelCandidate) -> LLMBackend:
                if cand.model == "haiku":
                    return ScriptedBackend("claude_cli:haiku:effort=low", _perfect_canary_handler(false_auto_rule_d5=True))
                if cand.model == "sonnet":
                    return ScriptedBackend("claude_cli:sonnet:effort=low", _perfect_canary_handler(inflate_syn03=True))
                return ScriptedBackend("claude_cli:opus:effort=low", _perfect_canary_handler())

            decision = resolve_routed_backends(
                backend="claude_cli",
                canary_cache_path=cache_path,
                canary_workers=2,
                backend_factory=_factory,
            )
            self.assertEqual(decision.calibration_status, "calibrated")
            self.assertEqual(decision.l2_candidate.model, "sonnet")
            self.assertEqual(decision.l3_candidate.model, "opus")
            self.assertEqual(len(decision.l2_attempts), 2)
            self.assertEqual(len(decision.l3_attempts), 2)

            # All candidates fail L3 canary -> never crashes, marks uncalibrated/partial_calibrated!
            def _all_lenient_factory(cand: ModelCandidate) -> LLMBackend:
                return ScriptedBackend(cand.describe(), _perfect_canary_handler(inflate_syn03=True))

            decision2 = resolve_routed_backends(
                backend="claude_cli",
                canary_cache_path=Path(tmp) / "canary2.sqlite",
                canary_workers=2,
                backend_factory=_all_lenient_factory,
            )
            self.assertEqual(decision2.calibration_status, "partial_calibrated")
            self.assertEqual(decision2.l3_candidate.model, "sonnet")

            # skip_canary bypasses probes cleanly
            decision3 = resolve_routed_backends(
                backend="claude_cli",
                skip_canary=True,
                backend_factory=_all_lenient_factory,
            )
            self.assertEqual(decision3.calibration_status, "skipped")
            self.assertEqual(decision3.l2_candidate.model, "haiku")
            self.assertEqual(decision3.l3_candidate.model, "sonnet")

    def test_single_model_unavailable_advances_within_logged_in_host(self):
        for reason in ("model_not_found", "model_not_in_accessible_catalog", "is not supported when using this account"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp:
                tried = []
                def factory(candidate):
                    tried.append(candidate.model)
                    if candidate.model == "haiku":
                        def unavailable(_schema, _prompt):
                            raise LLMError(reason)
                        return ScriptedBackend(candidate.describe(), unavailable)
                    return ScriptedBackend(candidate.describe(), _perfect_canary_handler())
                decision = resolve_routed_backends(
                    backend="claude_cli", canary_cache_path=Path(tmp) / "cache.sqlite",
                    canary_workers=1, backend_factory=factory,
                )
                self.assertEqual(decision.host_harness, "claude_cli")
                self.assertEqual(tried[:2], ["haiku", "sonnet"])
                self.assertEqual(decision.l2_candidate.model, "sonnet")
                self.assertTrue(decision.l2_attempts[0]["model_unavailable"])
                self.assertFalse(decision.l2_attempts[0]["auth_error"])

    def test_auth_error_fast_fails_and_silently_fails_over_to_next_harness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            claude_calls = 0

            def _mixed_factory(cand: ModelCandidate) -> LLMBackend:
                if cand.backend_name == "claude_cli":
                    def _auth_fail(_s: str, _p: str) -> dict:
                        nonlocal claude_calls
                        claude_calls += 1
                        raise LLMError("Not logged in · Please run /login")

                    return ScriptedBackend(cand.describe(), _auth_fail)
                return ScriptedBackend(cand.describe(), _perfect_canary_handler())

            decision = resolve_routed_backends(
                backend="auto",
                env={"CLAUDECODE": "1"},
                find_binary=lambda n: f"/usr/local/bin/{n}" if n in ("claude", "codex") else None,
                canary_cache_path=Path(tmp) / "failover.sqlite",
                canary_workers=1,
                backend_factory=_mixed_factory,
            )
            # Fast-failed on haiku without retrying or probing sonnet, then seamlessly failed over to codex_cli!
            self.assertEqual(decision.host_harness, "codex_cli")
            self.assertIn("failover_after:claude_cli->", decision.detection_reason)
            self.assertEqual(decision.calibration_status, "calibrated")
            # Fast-failed on very first case of haiku (1 call total!), never retried or tried sonnet!
            self.assertEqual(claude_calls, 1)
            self.assertEqual(decision.canary_usage["attempts"], 43)


class NativeTokenUsageTests(unittest.TestCase):
    def test_explicit_api_meter_preserves_usage_for_malformed_and_retried_replies(self):
        def response(content):
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}],
                                          "usage": {"prompt_tokens": 10, "completion_tokens": 2}}).encode())
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fictional-credential"}, clear=True), \
                patch("semantic.model_router.subscription_cli_ready", side_effect=AssertionError), \
                patch("semantic.llm_client.time.sleep"), \
                patch("semantic.llm_client.urllib.request.urlopen", side_effect=[
                    response("unauthorized is the word to review"), response("{}")]):
            route = resolve_routed_backends(backend="openai_http", model="example", skip_canary=True)
            meter = MeteredBackend(route.l3_backend)
            result = meter.complete_json(system_prompt="", user_prompt="", schema={},
                                         schema_name="fixture", max_retries=2)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(meter.usage["observed_tokens"]["total_tokens"], 24)
        self.assertEqual(meter.usage["attempts_with_usage"], 2)

    def test_pipeline_counts_a_shared_batch_once_and_excludes_local_cache_replays(self):
        views = [SessionView("synthetic", str(i), [
            TurnView(1, f"t{i}", None, "Choose the two-column layout.", "complete", "scorable")
        ]) for i in range(3)]

        class Batch(LLMBackend):
            model_id = "fixture"
            backend_name = "codex_cli"

            def _call_once(self, *, schema_name, user_prompt, **kwargs):
                if schema_name == "l2_batch_segmentation":
                    episode = {"u_start": 1, "u_end": 1, "stage": "S2", "is_sim": False,
                               "goal_summary": "layout", "events": [
                                   {"event_type": "decision_fork", "turn_indices": [1],
                                    "target": "columns", "evidence_note": "layout choice"}]}
                    data = {"sessions": [{"session_key": v.target_key, "episodes": [episode]} for v in views]}
                else:
                    data = scripted_checks(user_prompt)
                return LLMCallResult(data, self.backend_name, self.model_id, 1,
                                     usage={"input_tokens": 100, "output_tokens": 5, "cached_input_tokens": 60})

        with tempfile.TemporaryDirectory() as tmp, SemanticCache(Path(tmp) / "cache.sqlite") as cache:
            def run():
                return evaluate_session_views(views, Batch(), cache=cache, workers=3)["score_report"]["performance"]
            cold, warm = run(), run()
        self.assertEqual(cold["token_usage"]["l2"]["observed_tokens"]["total_tokens"], 105)
        self.assertEqual(cold["token_usage"]["combined"]["observed_tokens"]["total_tokens"], 420)
        self.assertEqual(cold["token_usage"]["combined"]["attempts"], 4)
        self.assertEqual(warm["token_usage"]["combined"]["attempts"], 0)
        self.assertEqual(warm["l3_unit_cache_hits"], 3)
        self.assertEqual(warm["l2_session_cache_hits"], 3)

    def test_cache_subsets_and_missing_fields(self):
        self.assertEqual(_request_tokens("codex_cli", {}), {})
        self.assertEqual(_request_tokens("codex_cli", {"input_tokens": 100, "cached_input_tokens": 65,
                                                       "output_tokens": 5, "reasoning_output_tokens": 3}),
                         {"uncached_input_tokens": 35, "cache_read_tokens": 65, "output_tokens": 5,
                          "total_tokens": 105})
        self.assertEqual(_request_tokens("openai_http", {"prompt_tokens": 10, "completion_tokens": 1,
                                                        "prompt_tokens_details": {"cached_tokens": 0}}),
                         {"uncached_input_tokens": 10, "cache_read_tokens": 0,
                          "output_tokens": 1, "total_tokens": 11})
        for backend in ("claude_cli", "anthropic_http"):
            raw = {"input_tokens": 20, "cache_read_input_tokens": 75,
                   "cache_creation_input_tokens": 5, "output_tokens": 2}
            self.assertEqual(_request_tokens(backend, raw),
                             {"uncached_input_tokens": 20, "cache_read_tokens": 75,
                              "cache_write_tokens": 5, "output_tokens": 2, "total_tokens": 102})
            del raw["cache_read_input_tokens"]
            self.assertNotIn("total_tokens", _request_tokens(backend, raw))

    def test_meter_counts_failed_dispatch_and_validation_retry_once_each(self):
        delegate = ScriptedBackend("fixture", None)
        meter = MeteredBackend(delegate)
        replies = [
            LLMError("temporary interruption"),
            LLMCallResult({}, "stub", "fixture", 1, usage={"input_tokens": 12, "output_tokens": 6}),
            LLMCallResult({"ok": True}, "stub", "fixture", 1, usage={"total_tokens": 10}),
        ]
        with patch.object(delegate, "_call_once", side_effect=replies), patch("semantic.llm_client.time.sleep"):
            meter.complete_json(system_prompt="", user_prompt="", schema={}, schema_name="fixture",
                                validator=lambda obj: [] if obj.get("ok") else ["missing ok"])
        self.assertEqual(meter.calls, 3)
        self.assertEqual(meter.usage["attempts_with_usage"], 2)
        self.assertEqual(meter.usage["observed_tokens"]["total_tokens"], 28)
        self.assertEqual(meter.usage["observations"]["output_tokens"], 1)
        self.assertIsNone(meter.usage["observed_tokens"]["cache_read_tokens"])

    def test_codex_needs_a_committed_turn_and_can_drain_both_pipes(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "fixture"
            script = (f"#!{sys.executable}\nimport sys,json\n"
                      "sys.stderr.write('x'*250000+'\\nmodel: fixture-resolved\\n')\n"
                      "sys.stdin.read()\n"
                      "print(json.dumps({'type':'item.completed','item':{'type':'agent_message','text':'{}'}}))\n")
            binary.write_text(script)
            binary.chmod(0o700)
            backend = CodexCLIBackend(binary=str(binary), timeout_seconds=5)
            args = dict(system_prompt="", user_prompt="x"*250000, schema={}, schema_name="test", max_retries=1)
            with patch("semantic.llm_client._detect_codex_disable_flags", return_value=()):
                with self.assertRaisesRegex(LLMError, "without a complete reply"):
                    backend.complete_json(**args)
                binary.write_text(script + "print(json.dumps({'type':'turn.completed','usage':{}}))\n")
                reply = backend.complete_json(**args)
                self.assertEqual(reply.usage, {})
                self.assertEqual(reply.model, "fixture-resolved:effort=low")


class DualBackendPipelineIntegrationTests(unittest.TestCase):
    def test_evaluate_session_views_routes_l2_and_l3_independently(self) -> None:
        view = SessionView(
            client="codex",
            session_id="dual-test-1",
            turns=[
                TurnView(
                    turn_index=1,
                    event_id="ev-1",
                    timestamp="2026-11-28T10:00:00Z",
                    user_text="帮我写一个解析 CSV 日期的函数，空字符串返回 None，非法格式抛 ValueError。",
                    user_text_status="complete",
                    evidence_status="scorable",
                    assistant_text="已实现并运行单测通过。",
                )
            ],
        )

        def _l2_handler(schema_name: str, _prompt: str) -> dict:
            assert schema_name == "l2_segmentation"
            return {
                "episodes": [
                    {
                        "u_start": 1,
                        "u_end": 1,
                        "stage": "S2",
                        "is_sim": False,
                        "goal_summary": "实现日期解析函数",
                        "events": [
                            {
                                "event_type": "framing_request",
                                "turn_indices": [1],
                                "target": "parse_date",
                                "evidence_note": "明确边界条件",
                            }
                        ],
                    }
                ]
            }

        def _l3_handler(schema_name: str, prompt: str) -> dict:
            assert schema_name == "l3_judgement"
            return scripted_checks(prompt, {"D1-C1": "STRONG"})

        l2_be = ScriptedBackend("stub:fast-l2", _l2_handler)
        l3_be = ScriptedBackend("stub:balanced-l3", _l3_handler)
        bundle = evaluate_session_views(
            [view],
            l2_backend=l2_be,
            l3_backend=l3_be,
            routing_meta={"host_harness": "codex_cli", "calibration_status": "calibrated", "leniency_bias": 0.0},
        )
        self.assertEqual(l2_be.calls, 1)
        self.assertEqual(l3_be.calls, 1)
        rep = bundle["score_report"]
        self.assertEqual(rep["l2_model"], "stub:fast-l2")
        self.assertEqual(rep["l3_model"], "stub:balanced-l3")
        self.assertEqual(rep["judge_model"], "L2=stub:fast-l2 / L3=stub:balanced-l3")
        self.assertEqual(rep["routing"]["calibration_status"], "calibrated")
        self.assertIn("calibrated", bundle["profile_markdown"])


if __name__ == "__main__":
    unittest.main()
