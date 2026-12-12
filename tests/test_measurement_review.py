"""Offline counterexamples for reporting, denominators and blind validation."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
import unittest

from scripts.build_report import _compute_breakdowns, render_html
from semantic.llm_client import ClaudeCLIBackend, CodexCLIBackend, LLMError, MeteredBackend
from semantic.model_router import resolve_routed_backends
from scripts.validate_semantic import _compare_dual_runs, run_dual_holdout, select_stratified_holdout
from semantic.context_builder import build_session_view
from semantic.sampler import plan_semantic_sample
from semantic.scoring import aggregate_scores, dimension_status_description
from semantic.subagent_bridge import _load_selected_views
from tests.test_two_stage_pipeline import FixedTwoPassJudge


def make_run(starts, verdict="BASIC", cutoff=1):
    key = ["demo", "1"]
    episodes = [{"stage": "S1", "u_start": i, "u_end": j-1} for i, j in zip(starts, starts[1:] + [6])]
    l2 = [{"session_key": key, "episodes": episodes}]
    check = {"check_id": "D4-C1", "target": "A", "actor_attribution": "human_authored", "verdict": verdict}
    l3 = [{"session_key": key, "episodes": [{"decision_cutoff": cutoff, "checks": [check]}]}]
    return {"l2_sessions": l2, "l3_sessions": l3, "score_report": aggregate_scores(l2, l3)}


class MeasurementReview(unittest.TestCase):
    def test_partial_progress_never_rounds_up_to_the_display_threshold(self):
        self.assertNotIn("8.0/8", dimension_status_description({"effective_n": 7.99}))

    def test_same_precursor_is_not_the_same_decision(self):
        a, b = make_run([1]), make_run([1])
        for run, cutoff in ((a, 2), (b, 5)):
            run["l2_sessions"][0]["episodes"][0]["events"] = [
                {"event_type": "decision_fork", "target": "post", "turn_indices": [1, cutoff]}]
        matches = _compare_dual_runs(a, b)["event_matches"]
        self.assertEqual(matches["matched"], 1)
        self.assertEqual(matches["exact_cutoff_matches"], 0)
        self.assertEqual(matches["exact_cutoff_recall"], 0)

    def test_a_boundary_cannot_match_twice(self):
        comp = _compare_dual_runs(make_run([1, 2, 4]), make_run([1, 3]))
        self.assertEqual(comp["boundary_exact_agreement"], 0)
        self.assertEqual(comp["boundary_tol1_agreement"], 0.6667)

    def test_no_comparable_evidence_is_unknown(self):
        run = make_run([1])
        run["l2_sessions"][0]["episodes"][0]["stage"] = None
        comp = _compare_dual_runs(run, run)
        for key in ("max_dimension_drift_pp", "boundary_exact_agreement", "boundary_tol1_agreement",
                    "turn_stage_agreement", "s3_s4_confusion_rate"):
            self.assertIsNone(comp[key])
        self.assertEqual(comp["dimensions_compared"], 0)

    def test_only_matching_decisions_are_paired(self):
        a, b = make_run([1]), make_run([1], "STRONG")
        row = _compare_dual_runs(a, b)["paired_checks"]["D4-C1"]
        self.assertEqual((row["paired"], row["same_tier"], row["mean_b_minus_a_pp"]), (1, 0, 50))
        row = _compare_dual_runs(a, make_run([1], "STRONG", cutoff=2))["paired_checks"]["D4-C1"]
        self.assertEqual((row["paired"], row["unpaired_a"], row["unpaired_b"]), (0, 1, 1))
        self.assertIsNone(row["mean_b_minus_a_pp"])

    def test_dual_same_model_is_independent_and_people_never_pool(self):
        with TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            local, friend, out = [Path(root) / name for name in ("local", "friend", "out")]
            for path, n in [(local, 8), (friend, 5)]:
                path.mkdir()
                sample = {"client": "codex", "session_id": "same", "turns": [
                    {"user_text": "排版", "event_id": f"evt-{i}"} for i in range(n)]}
                (path / "canonical_sessions.jsonl").write_text(json.dumps(sample) + "\n")
            a, b = FixedTwoPassJudge(), FixedTwoPassJudge()
            bundle = run_dual_holdout(local, friend, out, a, b, workers=1)
            self.assertEqual(a.requests, b.requests)
            self.assertEqual(b.requests.count("l2_segmentation"), 2)
            self.assertEqual(b.requests.count("l3_judgement"), 13)
            self.assertEqual(len(bundle["cohorts"]), 2)
            self.assertNotIn("comparison", bundle)
            for group, n in zip(bundle["cohorts"].values(), [8, 5]):
                self.assertEqual(group["comparison"]["paired_checks"]["D4-C1"]["paired"], n)
                self.assertEqual(group["score_report_a"]["composite"]["total_valid_checks"], n)

    def test_holdout_and_production_receive_the_same_handoff_information(self):
        with TemporaryDirectory() as root:
            row = {"client": "codex", "session_id": "fiction", "turns": [
                {"user_text": "接着上个会话", "event_id": f"evt-{i}"} for i in range(8)]}
            telemetry = {"M5": {"cross_session_handoff_ratio": {"by_session": {
                "codex/fiction": {"prior_session_id": 1}}}}}
            (Path(root) / "canonical_sessions.jsonl").write_text(json.dumps(row) + "\n")
            (Path(root) / "raw_telemetry.json").write_text(json.dumps(telemetry))
            views, _ = select_stratified_holdout(Path(root), None)
            live, *_ = _load_selected_views(root)
            self.assertTrue(live[0].d5_context)
            self.assertEqual(views[0].d5_context, live[0].d5_context)

    def test_partial_counts_and_rates_must_agree(self):
        run = make_run([1])
        for sampling in ({"sampled_sessions": 10, "completed_sessions": 6},
                         {"episodes": {"selected_episodes": 10, "completed_episodes": 6}}):
            report = aggregate_scores(run["l2_sessions"], run["l3_sessions"], sampling_meta=sampling)
            self.assertEqual(report["composite"]["graduation_status"], "execution_degraded_unscored")
        with self.assertRaisesRegex(ValueError, "l3_execution_gap_ratio"):
            aggregate_scores([], [], execution_meta={"l3_selected_episodes": 10, "l3_completed_episodes": 6,
                                                      "l3_execution_gap_ratio": 0.0})
        report = aggregate_scores(run["l2_sessions"], run["l3_sessions"],
                                  execution_meta={"l3_selected_episodes": 10, "l3_failed_episodes": 3})
        self.assertFalse(report["coverage"]["execution_degraded"])
        self.assertEqual(report["coverage"]["execution"]["l3_execution_gap_ratio"], 0.3)

    def test_legacy_session_only_gap_and_qualified_gui_selection(self):
        rows = [{"client": "demo", "session_id": "hidden", "text_observed": False,
                 "turns": [{"event_id": "a", "user_text": ""}]},
                {"client": "demo", "session_id": "one", "turns": [{"event_id": "b", "user_text": "x"}]}]
        self.assertEqual(build_session_view(rows, rows[0]).turns[0].evidence_status, "unscorable_evidence_gap")
        plan = plan_semantic_sample(rows)
        self.assertEqual(plan.selected_sessions, rows[1:])
        self.assertEqual(plan.metadata["full_snapshot_gap_stats"]["gap_ratio"], 0.5)
        with TemporaryDirectory() as root:
            (Path(root) / "canonical_sessions.jsonl").write_text("".join(json.dumps(s) + "\n" for s in rows))
            views, *_, meta = _load_selected_views(root, session_ids={"demo:one"})
            self.assertEqual([v.target_key for v in views], ["demo:one"])
            self.assertEqual(meta["full_snapshot_gap_stats"]["gap_ratio"], 0.5)

    def test_observation_and_single_session_are_visible_separately(self):
        run = make_run([1], verdict="STRONG")
        checks = run["l3_sessions"][0]["episodes"][0]["checks"]
        checks.extend(dict(checks[0], target=str(i)) for i in range(7))
        report = aggregate_scores(run["l2_sessions"], run["l3_sessions"])
        self.assertEqual(report["dimensions"]["D4"]["contributing_sessions"], 1)
        self.assertEqual(report["dimensions"]["D4"]["effective_n"], 8)
        report["performance"] = {"token_usage": {"combined": {
            "attempts": 12, "observations": {"total_tokens": 10}, "observed_tokens": {"total_tokens": 2093},
        }}}
        page = render_html({"report": report, "card": {"指令与执行": {"完整运行的每条真人输入平均步数": None},
                            "使用规模": {"已记录的总 Token": 0}}, "months": [], "clients": [], "cond_deleg": {}})
        self.assertIn("来自 1 场会话", page)
        self.assertIn("已知小计为 2,093 Token", page)
        self.assertIn("本组题目中暂无基础或失败判定", page)
        self.assertIn('class="kpi-val">0</div>', page)
        self.assertNotIn('class="kpi-val">None', page)
        self.assertNotIn("顶级协作大师", page)
        self.assertNotIn("尺子公平性检验", page)

    def test_only_d4_conditional_delegation_is_described_as_d4(self):
        with TemporaryDirectory() as tmp:
            run = make_run([1])
            row = run["l3_sessions"][0]["episodes"][0]["checks"][0]
            row.update(check_id="D3-C1", actor_attribution="human_conditional_delegation")
            directory = Path(tmp)
            (directory / "score_report.json").write_text("{}")
            for stage, fname in [("l2", "l2_episodes"), ("l3", "l3_judgements")]:
                (directory / f"{fname}.jsonl").write_text(json.dumps(run[f"{stage}_sessions"][0]))
            data = _compute_breakdowns(directory, None)
            self.assertEqual(sum(data["cond_deleg"].values()), 0)


class RuntimeRegressionTests(unittest.TestCase):
    args = dict(system_prompt="", user_prompt="fiction", schema={}, schema_name="test", max_retries=1)

    @staticmethod
    def codex_process(with_answer):
        proc = MagicMock()
        proc.stdin, proc.stderr = io.StringIO(), io.StringIO()
        proc.poll.return_value = 0
        events = [{"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 3}}]
        if with_answer:
            events.insert(0, {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}})
        proc.stdout = io.StringIO("".join(json.dumps(x) + "\n" for x in events))
        return proc

    @patch("semantic.llm_client._detect_codex_disable_flags", return_value=())
    def test_codex_slow_shutdown_keeps_committed_answer(self, _flags):
        proc = self.codex_process(True)
        proc.wait.side_effect = [subprocess.TimeoutExpired("fixture", limit) for limit in (0.15, 1.5)] + [0]
        with patch("semantic.llm_client.subprocess.Popen", return_value=proc):
            backend = MeteredBackend(CodexCLIBackend(binary="fixture"))
            self.assertEqual(backend.complete_json(**self.args).data, {})
            proc.kill.assert_called_once()
            self.assertEqual(backend.usage["observed_tokens"]["total_tokens"], 13)

    @patch("semantic.llm_client._detect_codex_disable_flags", return_value=())
    def test_usage_is_kept_for_failed_cli_replies(self, _flags):
        error = {"is_error": True, "result": "unavailable", "usage": {
            "input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}
        claude = subprocess.CompletedProcess([], 1, stdout=json.dumps(error), stderr="")
        with patch("semantic.llm_client.subprocess.Popen", return_value=self.codex_process(False)), \
                patch("semantic.llm_client.subprocess.run", return_value=claude):
            for delegate in (CodexCLIBackend(binary="fixture"), ClaudeCLIBackend(binary="fixture")):
                backend = MeteredBackend(delegate)
                with self.assertRaises(LLMError):
                    backend.complete_json(**self.args)
                self.assertEqual(backend.usage["observed_tokens"]["total_tokens"], 13)

    def test_login_status_timeout_does_not_switch_providers(self):
        with patch("semantic.llm_client.subprocess.run", side_effect=subprocess.TimeoutExpired([], 5)) as status:
            with self.assertRaisesRegex(LLMError, "cannot determine"):
                resolve_routed_backends(backend="auto", env={}, skip_canary=True, find_binary=lambda name: name)
            status.assert_called_once()
