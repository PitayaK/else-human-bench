"""Offline deterministic unit & integration tests for Phase 2 semantic pipeline."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from semantic.cache import SemanticCache
from semantic.context_builder import (
    SessionView,
    TurnView,
    build_calibration_view,
    build_session_view,
    render_turn_block,
)
from semantic.l2_segmenter import segment_session, stitch_window_episodes
from tests.semantic_fixtures import scripted_checks
from semantic.l3_judge import build_candidate_checks, judge_episode, judge_session
from semantic.llm_client import ClaudeCLIBackend, CodexCLIBackend, LLMBackend, LLMCallResult
from semantic.pipeline import evaluate_snapshot
from semantic.schemas import (
    L2_RESPONSE_SCHEMA,
    L3_RESPONSE_SCHEMA,
    validate_l2_session,
    validate_l2_window,
    validate_l3_output,
)
from semantic.scoring import aggregate_scores, render_profile_markdown
from tests.test_l1 import cleaned, fixture


class StubBackend(LLMBackend):
    """Deterministic scripted backend for offline testing of retries, windowing, and caching."""

    backend_name = "stub"

    def __init__(self, handler, model="stub-model-v1"):
        self._handler = handler
        self._model = model
        self.calls = 0

    @property
    def model_id(self) -> str:
        return self._model

    def _call_once(self, *, system_prompt: str, user_prompt: str, schema: dict, schema_name: str) -> LLMCallResult:
        self.calls += 1
        data = self._handler(self.calls, schema_name, user_prompt)
        return LLMCallResult(data=data, backend=self.backend_name, model=self._model, latency_ms=1)


class SemanticPipelineTests(unittest.TestCase):
    def test_cli_backends_enforce_zero_self_pollution_flags(self):
        codex = CodexCLIBackend(model="gpt-5.6-sol", reasoning_effort="low", binary="/usr/local/bin/codex")
        cmd = codex.build_command(workdir=Path("/tmp/w"), schema_path=Path("/tmp/s.json"), out_path=Path("/tmp/o.json"))
        self.assertIn("--ephemeral", cmd)
        self.assertIn("--ignore-user-config", cmd)
        self.assertIn("--ignore-rules", cmd)
        self.assertIn("read-only", cmd)
        self.assertIn("--output-schema", cmd)

        claude = ClaudeCLIBackend(model="sonnet", effort="low", binary="/usr/local/bin/claude")
        ccmd = claude.build_command(system_prompt="sys", schema=L2_RESPONSE_SCHEMA)
        self.assertIn("--no-session-persistence", ccmd)
        self.assertIn("--tools", ccmd)
        self.assertEqual(ccmd[ccmd.index("--tools") + 1], "")
        self.assertIn("--disable-slash-commands", ccmd)
        self.assertIn("--json-schema", ccmd)

    def test_schemas_reject_invalid_l2_and_pseudo_na_l3(self):
        # S0 emitting events is forbidden.
        bad_s0 = {
            "episodes": [
                {
                    "u_start": 1,
                    "u_end": 2,
                    "stage": "S0",
                    "is_sim": True,
                    "goal_summary": "roleplay",
                    "events": [
                        {"event_type": "revision_feedback", "turn_indices": [1], "target": "x", "evidence_note": "n"}
                    ],
                }
            ]
        }
        errs = validate_l2_window(bad_s0, [1, 2])
        self.assertTrue(any("S0" in e for e in errs))

        # Coverage gap rejected.
        gap_ep = {
            "episodes": [
                {"u_start": 1, "u_end": 1, "stage": "S1", "is_sim": False, "goal_summary": "a", "events": []},
                {"u_start": 3, "u_end": 3, "stage": "S2", "is_sim": False, "goal_summary": "b", "events": []},
            ]
        }
        self.assertTrue(validate_l2_window(gap_ep, [1, 2, 3]))

        # Non-conditional D3-C1 returning NO_OPPORTUNITY must be rejected (no pseudo-N/A!).
        cands = [
            {"candidate_id": "test-1", "check_id": "D3-C1", "event_type": "delivery_or_release_gate", "target": "auth"},
            {"candidate_id": "test-3", "check_id": "D3-C3", "event_type": "delivery_or_release_gate", "target": "auth"},
        ]
        bad_l3 = {
            "checks": [
                {
                    "candidate_id": "test-1", "check_id": "D3-C1",
                    "event_type": "delivery_or_release_gate",
                    "verdict": "NO_OPPORTUNITY",
                    "target": "auth",
                    "actor_attribution": "human_authored",
                    "evidence_turns": [2],
                    "reason": "hard to tell",
                }
            ]
        }
        l3_errs = validate_l3_output(bad_l3, cands, {1, 2})
        self.assertTrue(any("pseudo-N/A" in e for e in l3_errs))

        # Crediting model_only_uncredited as STRONG/BASIC must be rejected!
        bad_model_credit = {
            "checks": [
                {
                    "candidate_id": "test-1", "check_id": "D3-C1",
                    "event_type": "delivery_or_release_gate",
                    "verdict": "STRONG",
                    "target": "auth",
                    "actor_attribution": "model_only_uncredited",
                    "evidence_turns": [2],
                    "reason": "assistant ran tests",
                }
            ]
        }
        self.assertTrue(any("EXCLUDED_MODEL_ONLY" in e for e in validate_l3_output(bad_model_credit, cands, {1, 2})))

        # Conditional D3-C3 returning NO_OPPORTUNITY while D3-C1 returns FAIL or EXCLUDED_MODEL_ONLY is valid!
        good_l3 = {
            "checks": [
                {
                    "candidate_id": "test-1", "check_id": "D3-C1",
                    "event_type": "delivery_or_release_gate",
                    "verdict": "FAIL",
                    "target": "auth",
                    "actor_attribution": "human_authored",
                    "evidence_turns": [2],
                    "reason": "unverified risky release",
                },
                {
                    "candidate_id": "test-3", "check_id": "D3-C3",
                    "event_type": "delivery_or_release_gate",
                    "verdict": "NO_OPPORTUNITY",
                    "target": "auth",
                    "actor_attribution": "human_authored",
                    "evidence_turns": [],
                    "reason": "no explicit spillover risk",
                },
            ]
        }
        self.assertEqual(validate_l3_output(good_l3, cands, {1, 2}), [])

    def test_calibration_samples_all_adapt_cleanly(self):
        cal_path = Path(__file__).resolve().parents[1] / "docs/CALIBRATION_SAMPLES.json"
        data = json.loads(cal_path.read_text(encoding="utf-8"))
        count = 0
        for sample in data["samples"]:
            if "paired_cases" in sample:
                for case in sample["paired_cases"]:
                    view, main_seq, _exp = build_calibration_view(sample, case)
                    self.assertTrue(main_seq)
                    self.assertEqual([t.turn_index for t in view.turns], list(range(1, len(view.turns) + 1)))
                    count += 1
            else:
                view, main_seq, _exp = build_calibration_view(sample)
                self.assertTrue(main_seq)
                count += 1
        self.assertEqual(count, 20)

    def test_l2_retry_on_validation_error_and_s0_sim_context_pointer_and_gap_isolation(self):
        turns = [
            TurnView(1, "e1", None, "", "metadata_only", "unscorable_evidence_gap"),
            TurnView(2, "e2", None, "roleplay line 1", "complete", "scorable"),
            TurnView(3, "e3", None, "roleplay line 2", "complete", "scorable"),
            TurnView(4, "e4", None, "break character critique", "complete", "scorable"),
        ]
        view = SessionView(client="codex", session_id="s-gap-sim", turns=turns)

        def handler(attempt, schema_name, _prompt):
            self.assertEqual(schema_name, "l2_segmentation")
            if attempt == 1:
                # Bad output: omits turn 4 -> triggers feedback retry!
                return {
                    "episodes": [
                        {"u_start": 2, "u_end": 3, "stage": "S0", "is_sim": True, "goal_summary": "sim", "events": []}
                    ]
                }
            return {
                "episodes": [
                    {"u_start": 2, "u_end": 3, "stage": "S0", "is_sim": True, "goal_summary": "sim", "events": []},
                    {
                        "u_start": 4,
                        "u_end": 4,
                        "stage": "S4",
                        "is_sim": False,
                        "goal_summary": "critique",
                        "events": [
                            {
                                "event_type": "revision_feedback",
                                "turn_indices": [4],
                                "target": "dialogue",
                                "evidence_note": "specific critique",
                            }
                        ],
                    },
                ]
            }

        backend = StubBackend(handler)
        res = segment_session(view, backend)
        self.assertEqual(backend.calls, 2)
        self.assertEqual(validate_l2_session(res["episodes"], 4), [])
        # Turn 1 isolated as gap (never sent to LLM as S0!)
        self.assertEqual(res["episodes"][0]["evidence_status"], "unscorable_evidence_gap")
        self.assertIsNone(res["episodes"][0]["stage"])
        # Turn 4 S4 includes preceding S0 is_sim=true turns [2, 3] in context_pointers!
        s4 = res["episodes"][2]
        self.assertEqual(s4["stage"], "S4")
        self.assertIn(2, s4["context_pointers"]["prev_turn_indices"])
        self.assertIn(3, s4["context_pointers"]["prev_turn_indices"])

    def test_l2_windowing_and_s4_stitching_over_55_turns(self):
        turns = [TurnView(i, f"e{i}", None, f"polish iteration {i}", "complete", "scorable") for i in range(1, 56)]
        view = SessionView(client="codex", session_id="long-55", turns=turns)
        windows_seen = []

        def handler(_attempt, _schema, prompt):
            import re
            m = re.search(r"window_turn_indices=\[([^\]]+)\]", prompt)
            idxs = [int(x.strip()) for x in m.group(1).split(",")]
            windows_seen.append((idxs[0], idxs[-1]))
            if idxs[0] == 1:
                return {
                    "episodes": [
                        {"u_start": 1, "u_end": 5, "stage": "S2", "is_sim": False, "goal_summary": "build", "events": []},
                        {
                            "u_start": 6,
                            "u_end": idxs[-1],
                            "stage": "S4",
                            "is_sim": False,
                            "goal_summary": "polish",
                            "events": [
                                {
                                    "event_type": "revision_feedback",
                                    "turn_indices": [10, 25],
                                    "target": "ui",
                                    "evidence_note": "tweaks",
                                }
                            ],
                        },
                    ]
                }
            return {
                "episodes": [
                    {
                        "u_start": idxs[0],
                        "u_end": idxs[-1],
                        "stage": "S4",
                        "is_sim": False,
                        "goal_summary": "polish",
                        "events": [
                            {
                                "event_type": "revision_feedback",
                                "turn_indices": [idxs[-1]],
                                "target": "ui",
                                "evidence_note": "more tweaks",
                            }
                        ],
                    }
                ]
            }

        res = segment_session(view, StubBackend(handler))
        # 55 turns -> 30/10 windows: [1..30], [21..50], [41..55]
        self.assertEqual(windows_seen, [(1, 30), (21, 50), (41, 55)])
        self.assertEqual(validate_l2_session(res["episodes"], 55), [])
        # Continuous S4 across all 3 windows auto-merged into ONE S4 episode [6..55]!
        self.assertEqual(len(res["episodes"]), 2)
        self.assertEqual((res["episodes"][0]["stage"], res["episodes"][0]["u_start"], res["episodes"][0]["u_end"]), ("S2", 1, 5))
        self.assertEqual((res["episodes"][1]["stage"], res["episodes"][1]["u_start"], res["episodes"][1]["u_end"]), ("S4", 6, 55))
        self.assertEqual(len(res["episodes"][1]["events"]), 1)

    def test_l3_possible_text_sources_guardrail_and_incident_dedup(self):
        turns = [
            TurnView(
                1,
                "e1",
                None,
                "Detailed upstream agent prompt",
                "complete",
                "scorable",
                possible_text_sources=[{"source_client": "codex", "kind": "upstream_agent_proposal"}],
            ),
            TurnView(2, "e2", None, "Keep unlogged-in boundary intact", "complete", "scorable"),
        ]
        view = SessionView(client="claude_code", session_id="s-guard", turns=turns)
        ep = {
            "ep_uid": "claude_code:s-guard:1",
            "u_start": 1,
            "u_end": 2,
            "stage": "S2",
            "is_sim": False,
            "evidence_status": "scorable",
            "goal_summary": "guest view",
            "events": [
                {"event_type": "framing_request", "turn_indices": [1], "target": "guest"},
                {"event_type": "constrained_change", "turn_indices": [2], "target": "guest"},
                {"event_type": "constrained_change", "turn_indices": [2], "target": "Guest"},  # duplicate target
            ],
            "context_pointers": {"prev_turn_indices": [], "next_turn_indices": [], "external_refs": []},
        }
        cands = build_candidate_checks(view, ep)
        # framing_request on Turn 1 must be excluded by possible_text_sources guardrail!
        self.assertEqual([c["check_id"] for c in cands], ["D1-C3"])

    def test_three_rule_scoring_exact_math_and_d2_independence_and_graduation(self):
        def make_session_l3(checks_spec):
            l2 = [
                {
                    "session_key": ["codex", "s1"],
                    "episodes": [{"ep_uid": "codex:s1:1", "u_start": 1, "u_end": 20, "stage": "S4", "evidence_status": "scorable"}],
                }
            ]
            l3 = [
                {
                    "session_key": ["codex", "s1"],
                    "source_blind_spots": [],
                    "episodes": [
                        {
                            "ep_uid": "codex:s1:1",
                            "checks": [
                                {
                                    "check_id": row[0],
                                    "event_type": "framing_request",
                                    "verdict": row[1],
                                    "target": f"t-{i}",
                                    "actor_attribution": row[2] if len(row) > 2 else "human_authored",
                                    "evidence_turns": [1],
                                    "reason": "r",
                                }
                                for i, row in enumerate(checks_spec)
                            ],
                        }
                    ],
                }
            ]
            return l2, l3

        # Case 1: n2 = 4 earns 4/5 of the observed score, still below the display line of 8.
        # Also verify model_only_uncredited entries are strictly excluded from denominator!
        specs_small = (
            [("D1-C1", "STRONG")] * 5
            + [("D1-C1", "BASIC")] * 5  # D1 = (5*1.0 + 5*0.5)/10 = 0.75
            + [("D3-C1", "STRONG")] * 10
            + [("D3-C1", "STRONG", "model_only_uncredited")] * 20  # MUST be ignored!
            + [("D3-C1", "FAIL", "model_only_uncredited")] * 10  # MUST be ignored!
            + [("D4-C1", "BASIC")] * 10  # D4 = 0.50
            + [("D5-C1", "STRONG")] * 10  # D5 = 1.00
            + [("D2-C2", "STRONG")] * 2
            + [("D2-C2", "BASIC")] * 1
            + [("D2-C2", "FAIL")] * 1  # R2 = (2 + 0.5)/4 = 0.625
        )
        l2, l3 = make_session_l3(specs_small)
        rep = aggregate_scores(l2, l3)
        self.assertEqual(rep["coverage"]["excluded_model_only_checks"], 30)
        self.assertEqual(rep["composite"]["total_valid_checks"], 44)
        self.assertIn("样本不足（有效题 4.0/8）", rep["dimensions"]["D2"]["display"])
        self.assertAlmostEqual(rep["dimensions"]["D1"]["raw_score"], 0.75)
        self.assertAlmostEqual(rep["dimensions"]["D3"]["raw_score"], 1.0)
        self.assertAlmostEqual(rep["dimensions"]["D4"]["raw_score"], 0.5)
        self.assertIsNone(rep["dimensions"]["D2"]["raw_score_pct"])
        self.assertEqual(rep["dimensions"]["D2"]["observed_score_pct"], 62.5)
        self.assertEqual(rep["dimensions"]["D2"]["credit_score_pct"], 50)
        self.assertAlmostEqual(rep["composite"]["final_score_pct"], 75)
        self.assertEqual(rep["composite"]["graduation_status"], "provisional_partial_coverage")

        # Case 2: n2 = 8 (>= 8) -> 100% independent! Even if other 4 dims are 0% or 100%, S2_eff == R2!
        specs_low_active = (
            [("D1-C1", "FAIL")] * 12
            + [("D3-C1", "FAIL")] * 12
            + [("D4-C1", "FAIL")] * 12
            + [("D5-C1", "FAIL")] * 12
            + [("D2-C2", "STRONG")] * 6
            + [("D2-C2", "FAIL")] * 2
        )
        specs_high_active = (
            [("D1-C1", "STRONG")] * 12
            + [("D3-C1", "STRONG")] * 12
            + [("D4-C1", "STRONG")] * 12
            + [("D5-C1", "STRONG")] * 12
            + [("D2-C2", "STRONG")] * 6
            + [("D2-C2", "FAIL")] * 2
        )
        rep_lo = aggregate_scores(*make_session_l3(specs_low_active))
        rep_hi = aggregate_scores(*make_session_l3(specs_high_active))
        self.assertAlmostEqual(rep_lo["dimensions"]["D2"]["effective_score"], 0.75)
        self.assertAlmostEqual(rep_hi["dimensions"]["D2"]["effective_score"], 0.75)
        self.assertTrue(rep_hi["dimensions"]["D2"]["display"].startswith("75.0%"))
        # Total N = 56 >= 50 -> graduated m(N) = 1.0!
        self.assertEqual(rep_hi["composite"]["graduation_status"], "graduated")
        self.assertAlmostEqual(rep_hi["composite"]["final_score"], rep_hi["composite"]["raw_score"])

        # Case 3: Capture degradation (>30% metadata_only gap) -> unscored, not penalized as beginner!
        l2_deg = [
            {
                "session_key": ["gemini_desktop", "g1"],
                "episodes": [
                    {"ep_uid": "g1:1", "u_start": 1, "u_end": 8, "stage": None, "evidence_status": "unscorable_evidence_gap"},
                    {"ep_uid": "g1:2", "u_start": 9, "u_end": 10, "stage": "S2", "evidence_status": "scorable"},
                ],
            }
        ]
        rep_deg = aggregate_scores(l2_deg, l3)
        self.assertTrue(rep_deg["coverage"]["capture_degraded"])
        self.assertEqual(rep_deg["composite"]["graduation_status"], "capture_degraded_unscored")
        self.assertIsNone(rep_deg["composite"]["final_score"])
        md = render_profile_markdown(rep_deg)
        self.assertIn("日志采集缺口", md)

    def test_cache_invalidation_and_end_to_end_snapshot_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = root / "snap"
            snap.mkdir()
            s = fixture("demo", ["实现日期解析并补单测", "全绿了提交吧"],
                        dates=["2026-06-01T10:00:00Z", "2026-06-01T10:05:00Z"])
            rows, _ = cleaned(s)
            (snap / "canonical_sessions.jsonl").write_text(json.dumps(rows[0], ensure_ascii=False) + "\n")
            (snap / "manifest.json").write_text(json.dumps({"project": "else human bench"}))

            def handler(_attempt, schema_name, prompt):
                if schema_name == "l2_segmentation":
                    return {
                        "episodes": [
                            {
                                "u_start": 1,
                                "u_end": 2,
                                "stage": "S2",
                                "is_sim": False,
                                "goal_summary": "date parser",
                                "events": [
                                    {"event_type": "framing_request", "turn_indices": [1], "target": "date-parser", "evidence_note": "clear"},
                                    {"event_type": "delivery_or_release_gate", "turn_indices": [2], "target": "date-parser", "evidence_note": "green release"},
                                ],
                            }
                        ]
                    }
                return scripted_checks(prompt, {"D1-C1": "STRONG", "D3-C1": "BASIC"})

            out = root / "out"
            b1 = StubBackend(handler, model="stub-v1")
            res1 = evaluate_snapshot(snap, out, b1)
            self.assertEqual(b1.calls, 3)  # One L2 call, separate L3 decisions on two turns
            self.assertTrue((out / "l2_episodes.jsonl").is_file())
            self.assertTrue((out / "l3_judgements.jsonl").is_file())
            self.assertTrue((out / "score_report.json").is_file())
            self.assertTrue((out / "profile_v1.md").is_file())
            self.assertEqual(res1["score_report"]["composite"]["total_valid_checks"], 2)

            # Second run with identical cache/model/manifest hits cache with ZERO LLM calls!
            b2 = StubBackend(handler, model="stub-v1")
            evaluate_snapshot(snap, out, b2)
            self.assertEqual(b2.calls, 0)

            # Different model invalidates cache cleanly!
            b3 = StubBackend(handler, model="stub-v2")
            evaluate_snapshot(snap, out, b3)
            self.assertEqual(b3.calls, 3)

            # Shareable HTML report builder works cleanly on any eval output dir
            import importlib.util

            spec = importlib.util.spec_from_file_location(
                "build_report", Path(__file__).resolve().parents[1] / "scripts" / "build_report.py"
            )
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            data = mod._compute_breakdowns(out, snap)
            rendered = mod.render_html(data)
            self.assertIn("<!DOCTYPE html>", rendered)
            self.assertIn("<svg", rendered)
            self.assertIn("else human bench", rendered)


if __name__ == "__main__":
    unittest.main()
