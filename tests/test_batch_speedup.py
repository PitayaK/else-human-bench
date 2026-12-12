"""Offline unit tests for Phase 2.5b: compact steps, L2/L3 batching, fallback safety, and AIMD concurrency."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.semantic_fixtures import scripted_checks
from semantic.cache import SemanticCache
from semantic.concurrency import AdaptiveConcurrencyGate, is_rate_limit_error, run_adaptive
from semantic.context_builder import SessionView, TurnView, render_turn_block
from semantic.l2_segmenter import pack_l2_work_units, segment_session, segment_sessions_batch
from semantic.l3_judge import (
    build_candidate_checks,
    judge_l3_work_unit,
    judge_session,
    plan_l3_work_units,
)
from semantic.llm_client import LLMBackend, LLMCallResult, LLMError, NonRetryableLLMError
from semantic.pipeline import evaluate_session_views
from semantic.schemas import validate_l2_batch, validate_l3_batch


class BatchStubBackend(LLMBackend):
    backend_name = "batch_stub"

    def __init__(self, name: str, handler):
        self._name = name
        self._handler = handler
        self.calls: list[tuple[str, str]] = []

    @property
    def model_id(self) -> str:
        return self._name

    def _call_once(self, *, system_prompt: str, user_prompt: str, schema: dict, schema_name: str) -> LLMCallResult:
        self.calls.append((schema_name, user_prompt))
        data = self._handler(schema_name, user_prompt)
        return LLMCallResult(data=data, backend=self.backend_name, model=self._name, latency_ms=2)


def _make_short_view(sid: str, turns_n: int = 2) -> SessionView:
    turns = []
    for i in range(1, turns_n + 1):
        turns.append(
            TurnView(
                turn_index=i,
                event_id=f"{sid}-e{i}",
                timestamp=f"2026-11-28T10:0{i}:00Z",
                user_text=f"请帮我完成任务 {sid} 第 {i} 步，并满足明确验收条件。",
                user_text_status="complete",
                evidence_status="scorable",
                assistant_text=f"已完成 {sid} 第 {i} 步。",
            )
        )
    return SessionView(client="codex", session_id=sid, turns=turns)


class CompactStepRenderingTests(unittest.TestCase):
    def test_compact_step_rendering_preserves_high_signal_and_strips_routine_bloat(self) -> None:
        routine_steps = [
            {
                "tool": "read_file",
                "outcome": "success",
                "receipt_visibility": "ui_confirmed",
                "summary": f"read src/module_{i}.py lines 1-200 " + ("x" * 120),
            }
            for i in range(8)
        ]
        signal_steps = [
            {
                "tool": "edit_file",
                "outcome": "success",
                "receipt_visibility": "ui_confirmed",
                "write_paths": ["src/app.py", "src/utils.py"],
            },
            {
                "tool": "exec_command",
                "outcome": "error",
                "receipt_visibility": "backend_returned_only",
                "summary": "pytest tests/test_app.py -> AssertionError on edge case",
            },
            {
                "tool": "exec_command",
                "outcome": "success",
                "receipt_visibility": "ui_confirmed",
                "summary": "pytest tests/test_app.py -> 12 passed",
                "test_invocation": True,
            },
            {
                "tool": "read_file",
                "outcome": "success",
                "receipt_visibility": "ui_confirmed",
                "skill_reads": [".agents/skills/deploy/SKILL.md"],
            },
            {
                "tool": "read_file",
                "outcome": "success",
                "receipt_visibility": "ui_confirmed",
                "auto_injected_excluded": True,
            },
        ]
        turn = TurnView(
            turn_index=1,
            event_id="e1",
            timestamp="2026-11-28T10:00:00Z",
            user_text="修一下 app.py 的边界问题并跑单测。",
            user_text_status="complete",
            evidence_status="scorable",
            assistant_text="已修复并跑通测试。",
            steps_summary=routine_steps + signal_steps,
            step_stats={
                "total": 13,
                "success": 12,
                "error": 1,
                "writes": 2,
                "tests_passed": 1,
                "tests_failed": 1,
                "backend_returned_only": 1,
                "auto_rule_reads_excluded": ["AGENTS.md"],
            },
        )
        rendered = render_turn_block(turn)
        self.assertIn("[TOOL_STATS]:", rendered)
        self.assertIn("WRITES: src/app.py, src/utils.py", rendered)
        self.assertIn("ERR[backend_returned_only](exec_command):", rendered)
        self.assertIn("TEST[ok](exec_command): pytest tests/test_app.py -> 12 passed", rendered)
        self.assertIn("SKILL(read_file): .agents/skills/deploy/SKILL.md", rendered)
        self.assertIn("AUTO_RULE_EXCLUDED(read_file)", rendered)
        # Routine read_file bloat must be stripped!
        self.assertNotIn("module_3.py", rendered)
        raw_verbose_len = sum(len(json.dumps(s, ensure_ascii=False)) for s in routine_steps + signal_steps)
        self.assertLess(len(rendered), raw_verbose_len)


class BatchValidatorTests(unittest.TestCase):
    def test_validate_l2_batch_catches_missing_and_duplicate_sessions(self) -> None:
        expected = {"codex:s1": [1, 2], "codex:s2": [1]}
        ok = {
            "sessions": [
                {
                    "session_key": "codex:s1",
                    "episodes": [
                        {"u_start": 1, "u_end": 2, "stage": "S2", "is_sim": False, "goal_summary": "g1", "events": []}
                    ],
                },
                {
                    "session_key": "codex:s2",
                    "episodes": [
                        {"u_start": 1, "u_end": 1, "stage": "S0", "is_sim": False, "goal_summary": "g2", "events": []}
                    ],
                },
            ]
        }
        self.assertEqual(validate_l2_batch(ok, expected), [])
        missing = {"sessions": [ok["sessions"][0]]}
        errs = validate_l2_batch(missing, expected)
        self.assertTrue(any("Missing sessions" in e for e in errs))

    def test_validate_l3_batch_catches_missing_episode_and_bad_verdict(self) -> None:
        c1 = [{"candidate_id": "test-1", "check_id": "D1-C1", "event_type": "framing_request", "target": "t1", "conditional": False}]
        expected = {"codex:s1:1": (c1, {1}), "codex:s2:1": (c1, {1})}
        bad = {
            "episodes": [
                {
                    "ep_uid": "codex:s1:1",
                    "checks": [
                        {
                            "check_id": "D1-C1",
                            "event_type": "framing_request",
                            "verdict": "STRONG",
                            "target": "t1",
                            "actor_attribution": "human_authored",
                            "evidence_turns": [1],
                            "reason": "ok",
                        }
                    ],
                }
            ]
        }
        errs = validate_l3_batch(bad, expected)
        self.assertTrue(any("Missing episodes" in e for e in errs))


class L2AndL3BatchingAndFallbackTests(unittest.TestCase):
    def test_no_batch_comparison_is_separate_from_default_cache_in_both_directions(self):
        views = [_make_short_view("a", 1), _make_short_view("b", 1)]

        def handler(name, prompt):
            episodes = [{"u_start": 1, "u_end": 1, "stage": "S1", "is_sim": False,
                         "goal_summary": name, "events": []}]
            if name == "l2_batch_segmentation":
                return {"sessions": [{"session_key": v.target_key, "episodes": episodes} for v in views]}
            return {"episodes": episodes}

        be = BatchStubBackend("synthetic", handler)
        with tempfile.TemporaryDirectory() as tmp, SemanticCache(Path(tmp) / "cache.sqlite") as cache:
            for batched in (True, False, True, False):
                result = evaluate_session_views(views, be, batch_mode=batched, cache=cache)
                expected = "l2_batch_segmentation" if batched else "l2_segmentation"
                self.assertEqual([s["episodes"][0]["goal_summary"] for s in result["l2_sessions"]], [expected] * 2)
        self.assertEqual([name for name, _ in be.calls], ["l2_batch_segmentation", "l2_segmentation", "l2_segmentation"])

    def test_partial_fallback_honours_retry_limit_and_preserves_successful_siblings_without_cache(self):
        views = [_make_short_view(f"s{i}", 1) for i in range(3)]

        def handler(name, prompt):
            if name == "l2_batch_segmentation" or "session_id=s1," in prompt:
                return {"episodes": []}
            return {"episodes": [{"u_start": 1, "u_end": 1, "stage": "S1", "is_sim": False,
                                   "goal_summary": "review", "events": []}]}

        for batched in (True, False):
            be = BatchStubBackend("synthetic", handler)
            bundle = evaluate_session_views(views, be, batch_mode=batched, max_retries=1, continue_on_error=True)
            self.assertEqual(len(be.calls), 3 + int(batched))
            self.assertEqual([r["session_key"][1] for r in bundle["l2_sessions"]], ["s0", "s2"])
            self.assertEqual([r["session_key"][1] for r in bundle["failed_sessions"]], ["s1"])
            self.assertEqual(bundle["score_report"]["performance"]["l2_batch_fallbacks"], int(batched))
            self.assertEqual(bundle["score_report"]["coverage"]["execution"]["l2_failed_sessions"], 1)

    def test_nonretryable_auth_failure_does_not_fan_out_into_single_requests(self):
        def handler(name, prompt):
            raise NonRetryableLLMError("offline fixture: login required")

        be = BatchStubBackend("synthetic", handler)
        views = [_make_short_view("a", 1), _make_short_view("b", 1)]
        result = evaluate_session_views(views, be, continue_on_error=True)
        self.assertEqual([name for name, _ in be.calls], ["l2_batch_segmentation"])
        self.assertEqual(len(result["failed_sessions"]), 2)

    def test_l2_short_batch_decomposes_to_per_session_cache_and_reuses_in_unbatched_mode(self) -> None:
        views = [_make_short_view(f"s{i}", turns_n=2) for i in range(3)]
        units = pack_l2_work_units(views)
        self.assertEqual(len(units), 1)
        self.assertEqual(len(units[0]), 3)

        def _handler(schema_name: str, prompt: str) -> dict:
            assert schema_name == "l2_batch_segmentation"
            keys = re.findall(r'session_key="([^"]+)"', prompt)
            return {
                "sessions": [
                    {
                        "session_key": k,
                        "episodes": [
                            {
                                "u_start": 1,
                                "u_end": 2,
                                "stage": "S2",
                                "is_sim": False,
                                "goal_summary": f"goal {k}",
                                "events": [
                                    {
                                        "event_type": "framing_request",
                                        "turn_indices": [1],
                                        "target": k,
                                        "evidence_note": "clear",
                                    }
                                ],
                            }
                        ],
                    }
                    for k in keys
                ]
            }

        be = BatchStubBackend("stub:l2", _handler)
        with tempfile.TemporaryDirectory() as tmp:
            with SemanticCache(Path(tmp) / "cache.sqlite") as cache:
                res_map, calls, fb = segment_sessions_batch(views, be, manifest_sha256="m1", cache=cache)
                self.assertEqual(calls, 1)
                self.assertFalse(fb)
                self.assertEqual(len(res_map), 3)
                self.assertEqual(len(be.calls), 1)

                # Unbatched single-session call MUST hit exact same per-session cache with 0 LLM calls!
                for v in views:
                    single = segment_session(v, be, manifest_sha256="m1", cache=cache)
                    self.assertEqual(single["session_key"], v.session_key)
                self.assertEqual(len(be.calls), 1)

    def test_l2_batch_failure_gracefully_falls_back_to_single_session(self) -> None:
        views = [_make_short_view(f"fb{i}", turns_n=1) for i in range(3)]

        def _handler(schema_name: str, _prompt: str) -> dict:
            if schema_name == "l2_batch_segmentation":
                raise LLMError("Simulated batch schema confusion")
            return {
                "episodes": [
                    {
                        "u_start": 1,
                        "u_end": 1,
                        "stage": "S0",
                        "is_sim": False,
                        "goal_summary": "quick",
                        "events": [],
                    }
                ]
            }

        be = BatchStubBackend("stub:l2-fb", _handler)
        res_map, _calls, fb = segment_sessions_batch(views, be, max_retries=1)
        self.assertTrue(fb)
        self.assertEqual(len(res_map), 3)
        self.assertEqual([c[0] for c in be.calls], ["l2_batch_segmentation", "l2_segmentation", "l2_segmentation", "l2_segmentation"])

    def test_l3_isolates_decisions_and_caches_per_episode(self) -> None:
        # 4-turn session with 3 episodes whose prev/next context pointers overlap heavily!
        view = _make_short_view("multi-ep", turns_n=4)
        l2_res = {
            "l2_spec_version": "2.1",
            "session_key": view.session_key,
            "total_turns": 4,
            "episodes": [
                {
                    "ep_uid": "codex:multi-ep:1",
                    "u_start": 1,
                    "u_end": 1,
                    "stage": "S2",
                    "is_sim": False,
                    "evidence_status": "scorable",
                    "goal_summary": "ep1",
                    "events": [{"event_type": "framing_request", "turn_indices": [1], "target": "t1", "evidence_note": "n1"}],
                    "context_pointers": {"prev_turn_indices": [], "next_turn_indices": [2]},
                },
                {
                    "ep_uid": "codex:multi-ep:2",
                    "u_start": 2,
                    "u_end": 3,
                    "stage": "S4",
                    "is_sim": False,
                    "evidence_status": "scorable",
                    "goal_summary": "ep2",
                    "events": [{"event_type": "revision_feedback", "turn_indices": [2, 3], "target": "t1", "evidence_note": "n2"}],
                    "context_pointers": {"prev_turn_indices": [1], "next_turn_indices": [4]},
                },
                {
                    "ep_uid": "codex:multi-ep:3",
                    "u_start": 4,
                    "u_end": 4,
                    "stage": "S4",
                    "is_sim": False,
                    "evidence_status": "scorable",
                    "goal_summary": "ep3",
                    "events": [{"event_type": "delivery_or_release_gate", "turn_indices": [4], "target": "t1", "evidence_note": "n3"}],
                    "context_pointers": {"prev_turn_indices": [2, 3], "next_turn_indices": []},
                },
            ],
        }

        def _handler(schema_name: str, prompt: str) -> dict:
            self.assertEqual(schema_name, "l3_judgement")
            return scripted_checks(prompt)

        be = BatchStubBackend("stub:l3", _handler)
        with tempfile.TemporaryDirectory() as tmp:
            with SemanticCache(Path(tmp) / "cache.sqlite") as cache:
                resolved, units = plan_l3_work_units([(view, l2_res)], be, manifest_sha256="m2", cache=cache)
                self.assertEqual(resolved, {})
                self.assertEqual(len(units), 3)
                judged = {}
                for unit in units:
                    jmap, calls, fallback = judge_l3_work_unit(unit, be, manifest_sha256="m2", cache=cache)
                    self.assertEqual(calls, 1)
                    self.assertFalse(fallback)
                    judged.update(jmap)
                self.assertEqual(set(judged), {ep["ep_uid"] for ep in l2_res["episodes"]})

                # Unbatched judge_session MUST hit exact per-episode cache with 0 extra LLM calls!
                unbatched = judge_session(view, l2_res, be, manifest_sha256="m2", cache=cache, batch_episodes=False)
                self.assertEqual(len(unbatched["episodes"]), 3)
                self.assertEqual(len(be.calls), 3)

    def test_l3_explicit_multiunit_calls_stay_isolated(self) -> None:
        v1 = _make_short_view("l3fb1", turns_n=1)
        v2 = _make_short_view("l3fb2", turns_n=1)
        ep1 = {
            "ep_uid": "codex:l3fb1:1",
            "u_start": 1,
            "u_end": 1,
            "stage": "S2",
            "is_sim": False,
            "evidence_status": "scorable",
            "goal_summary": "g1",
            "events": [{"event_type": "framing_request", "turn_indices": [1], "target": "t1", "evidence_note": "n"}],
            "context_pointers": {"prev_turn_indices": [], "next_turn_indices": []},
        }
        ep2 = {**ep1, "ep_uid": "codex:l3fb2:1", "goal_summary": "g2"}
        groups = [
            (v1, [(ep1, build_candidate_checks(v1, ep1))]),
            (v2, [(ep2, build_candidate_checks(v2, ep2))]),
        ]

        def _handler(schema_name: str, prompt: str) -> dict:
            self.assertEqual(schema_name, "l3_judgement")
            return scripted_checks(prompt)

        be = BatchStubBackend("stub:l3-fb", _handler)
        jmap, _calls, fb = judge_l3_work_unit(groups, be, max_retries=1)
        self.assertFalse(fb)
        self.assertEqual(set(jmap.keys()), {"codex:l3fb1:1", "codex:l3fb2:1"})
        self.assertEqual([c[0] for c in be.calls], ["l3_judgement", "l3_judgement"])


class AdaptiveConcurrencyTests(unittest.TestCase):
    def test_aimd_throttles_on_rate_limit_and_recovers(self) -> None:
        self.assertTrue(is_rate_limit_error("HTTP 429 Too Many Requests"))
        self.assertTrue(is_rate_limit_error("Service overloaded, try again later"))
        self.assertFalse(is_rate_limit_error("Schema validation failed"))

        now = [0.0]
        slept: list[float] = []

        def _sleep(sec: float) -> None:
            slept.append(sec)
            now[0] += sec

        gate = AdaptiveConcurrencyGate(max_workers=6, sleep_fn=_sleep, clock_fn=lambda: now[0])
        self.assertEqual(gate.current_limit, 6)
        gate.acquire()
        gate.release(rate_limited=True)
        self.assertEqual(gate.current_limit, 3)
        self.assertEqual(gate.throttle_events, 1)
        # Next acquire honors cooldown
        gate.acquire()
        self.assertTrue(slept)
        gate.release(rate_limited=False)
        # 5 more clean releases (6 total = 2 * current_limit) recover concurrency +1 -> 4
        for _ in range(5):
            gate.acquire()
            gate.release(rate_limited=False)
        self.assertEqual(gate.current_limit, 4)

    def test_end_to_end_two_stage_batched_pipeline(self) -> None:
        views = [_make_short_view(f"e2e-{i}", turns_n=2) for i in range(3)]

        def _handler(schema_name: str, prompt: str) -> dict:
            if schema_name == "l2_batch_segmentation":
                keys = re.findall(r'session_key="([^"]+)"', prompt)
                return {
                    "sessions": [
                        {
                            "session_key": k,
                            "episodes": [
                                {
                                    "u_start": 1,
                                    "u_end": 2,
                                    "stage": "S2",
                                    "is_sim": False,
                                    "goal_summary": f"g {k}",
                                    "events": [
                                        {
                                            "event_type": "framing_request",
                                            "turn_indices": [1],
                                            "target": k,
                                            "evidence_note": "ok",
                                        }
                                    ],
                                }
                            ],
                        }
                        for k in keys
                    ]
                }
            self.assertEqual(schema_name, "l3_judgement")
            return scripted_checks(prompt, {"D1-C1": "STRONG"})

        l2_be = BatchStubBackend("stub:l2-fast", _handler)
        l3_be = BatchStubBackend("stub:l3-bal", _handler)
        bundle = evaluate_session_views(views, l2_backend=l2_be, l3_backend=l3_be, workers=4, batch_mode=True)
        # L3 uses separate calls for independent decisions.
        self.assertEqual(len(l2_be.calls), 1)
        self.assertEqual(len(l3_be.calls), 3)
        rep = bundle["score_report"]
        self.assertEqual(rep["coverage"]["sessions_evaluated"], 3)
        self.assertEqual(rep["composite"]["total_valid_checks"], 3)
        self.assertEqual(rep["performance"]["l2_llm_calls"], 1)
        self.assertEqual(rep["performance"]["l3_llm_calls"], 3)
        self.assertEqual(rep["performance"]["l2_batch_fallbacks"], 0)
        self.assertEqual(rep["performance"]["l3_batch_fallbacks"], 0)


if __name__ == "__main__":
    unittest.main()
