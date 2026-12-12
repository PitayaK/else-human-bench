"""Comprehensive offline unit tests for Phase 3 / L4:
- Host-native concurrent Subagent Bridge (preflight, canary cache, bounded shards, L2/L3 retry & SQLite checkpointing)
- Zero-self-report, privacy-hardened `anonymous_submission.json` & hostile privacy-audit checks
- `submit_anonymous.py` consent guard, dry-run, HTTPS enforcement, and local loopback POST
- User-agnostic dynamic HTML report generation (`scripts/build_report.py`)
- Portable single-gate Skill (`skills/else-human-bench/SKILL.md` & references) sanity & privacy checks
"""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_report, subagent_bridge as bridge_cli, submit_anonymous
from semantic.canary import build_canary_case_view, load_canary_suite
from semantic.l3_judge import build_candidate_checks
from semantic.llm_client import LLMError
from semantic.subagent_bridge import (
    _binding,
    _subscription_cli_ready,
    export_canary_pack,
    export_l2_shards,
    import_l2_and_export_l3,
    import_l3_and_score,
    preflight_snapshot,
    score_canary_pack,
)
from semantic.submission import (
    SUBMISSION_SCHEMA_VERSION,
    audit_submission_privacy,
    build_anonymous_submission,
    build_and_save_submission,
    render_submission_preview,
)


def setUpModule():
    install_hash = patch("semantic.submission._get_install_dedup_hash", return_value=None)
    install_hash.start()
    unittest.addModuleCleanup(install_hash.stop)


def _make_canonical_session(
    client: str,
    sid: str,
    turns: list[dict],
    *,
    started_at: str = "2026-09-15T10:00:00+08:00",
    workspace: str | None = "/Users/alice/secret-project",
) -> dict:
    return {
        "client": client,
        "session_id": sid,
        "started_at": started_at,
        "workspace": workspace,
        "title": "Secret private title",
        "turns": turns,
    }


def _make_turn(idx: int, user_text: str, assistant_text: str = "Done.", *, metadata_only: bool = False) -> dict:
    return {
        "turn_index": idx,
        "event_id": f"ev-{idx}",
        "timestamp": f"2026-09-15T10:{idx:02d}:00+08:00",
        "user_text": "" if metadata_only else user_text,
        "user_text_status": "metadata_only" if metadata_only else "present",
        "assistant_text": "" if metadata_only else assistant_text,
        "steps": [],
    }


def _write_snapshot(snap_dir: Path, sessions: list[dict], raw_telemetry: dict | None = None) -> None:
    snap_dir.mkdir(parents=True, exist_ok=True)
    with (snap_dir / "canonical_sessions.jsonl").open("w", encoding="utf-8") as f:
        for s in sessions:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    (snap_dir / "manifest.json").write_text(json.dumps({"files": {}}, indent=2), encoding="utf-8")
    telemetry = {"M1": {}} if raw_telemetry is None else raw_telemetry
    (snap_dir / "raw_telemetry.json").write_text(json.dumps(telemetry, ensure_ascii=False), encoding="utf-8")


def _receipt(shard, results):
    Path(shard["output_path"]).write_text(json.dumps({"binding": shard["binding"], "results": results},
                                                     ensure_ascii=False), encoding="utf-8")


def _l2_reply(item):
    indices = item["expected_turn_indices"]
    return {"episodes": [{"u_start": indices[0], "u_end": indices[-1], "stage": "S2", "is_sim": False,
                          "goal_summary": "制作陈列登记卡", "events": [{"event_type": "framing_request",
                          "turn_indices": [indices[0]], "target": "登记卡", "evidence_note": "给定格式"}]}]}


def _l3_reply(item):
    return {"checks": [{**{k: c[k] for k in ("candidate_id", "check_id", "event_type", "target")},
                        "actor_attribution": "human_authored", "verdict": "BASIC",
                        "evidence_turns": c["event_turn_indices"], "reason": "给出方向"}
                       for c in item["candidates"]]}


class PreflightAndShardPackingTests(unittest.TestCase):
    @patch("semantic.subagent_bridge._subscription_cli_ready", return_value=True)
    @patch("semantic.subagent_bridge.detect_available_harnesses", return_value=[("codex_cli", "installed_cli:codex")])
    def test_preflight_readiness_states(self, detect, ready) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)

            # 1. Missing / empty snapshot -> empty_or_web_only
            r_empty = preflight_snapshot(t / "nonexistent")
            self.assertEqual(r_empty["readiness_status"], "empty_or_web_only")
            self.assertEqual(r_empty["recommended_track"], "stop_friendly_notice")

            # 2. 100% metadata_only web stubs -> empty_or_web_only
            s_web = t / "snap_web"
            _write_snapshot(
                s_web,
                [_make_canonical_session("gemini_desktop", "g1", [_make_turn(1, "", metadata_only=True)])],
            )
            r_web = preflight_snapshot(s_web)
            self.assertEqual(r_web["readiness_status"], "empty_or_web_only")
            self.assertEqual(r_web["scorable_sessions"], 0)
            self.assertEqual(r_web["recommended_track"], "stop_friendly_notice")
            detect.assert_not_called()
            ready.assert_not_called()

            # 3. Low-log snapshot (<5 scorable sessions) -> low_log_warning
            s_low = t / "snap_low"
            _write_snapshot(
                s_low,
                [_make_canonical_session("codex", "c1", [_make_turn(1, "帮我写个脚本"), _make_turn(2, "测试通过")])],
            )
            r_low = preflight_snapshot(s_low)
            self.assertEqual(r_low["readiness_status"], "low_log_warning")
            self.assertEqual(r_low["recommended_track"], "local_cli")

            # 4. Capture-degraded (>30% metadata_only turns) -> capture_degraded
            s_deg = t / "snap_deg"
            _write_snapshot(
                s_deg,
                [
                    _make_canonical_session(
                        "codex",
                        f"s{i}",
                        [_make_turn(1, "hello"), _make_turn(2, "", metadata_only=True)],
                    )
                    for i in range(6)
                ],
            )
            r_deg = preflight_snapshot(s_deg)
            self.assertEqual(r_deg["readiness_status"], "capture_degraded")
            self.assertGreater(r_deg["gap_ratio"], 0.30)
            self.assertEqual(r_deg["recommended_track"], "local_cli")

            # 5. Ready snapshot (>=5 scorable sessions & >=10 scorable turns) -> ready
            s_ok = t / "snap_ok"
            _write_snapshot(
                s_ok,
                [
                    _make_canonical_session(
                        "codex",
                        f"ok-{i}",
                        [_make_turn(1, "实现模块并跑单测"), _make_turn(2, "全绿，提交吧")],
                    )
                    for i in range(6)
                ],
            )
            r_ok = preflight_snapshot(s_ok, output_dir=t / "out_ok")
            self.assertEqual(r_ok["readiness_status"], "ready")
            self.assertEqual(r_ok["local_cli_harnesses"], ["codex_cli"])
            saved = json.loads((t / "out_ok" / "preflight.json").read_text())
            self.assertEqual(saved["recommended_track"], "local_cli")
            detect.assert_called_with(allow_paid_api=False)

    def test_preflight_falls_back_to_host_without_subscription_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "snapshot"
            _write_snapshot(snap, [_make_canonical_session("cursor", "sample", [_make_turn(1, "给出两版草稿")])])
            with patch("semantic.subagent_bridge.detect_available_harnesses", side_effect=LLMError("no subscription CLI")) as detect:
                result = preflight_snapshot(snap)
            self.assertEqual(result["readiness_status"], "low_log_warning")
            self.assertEqual(result["local_cli_harnesses"], [])
            self.assertEqual(result["recommended_track"], "host_subagent")
            detect.assert_called_once_with(allow_paid_api=False)

            installed = [("codex_cli", "installed_cli:codex"), ("claude_cli", "installed_cli:claude")]
            with patch("semantic.subagent_bridge.detect_available_harnesses", return_value=installed):
                for usable, track in [([], "host_subagent"), (["claude_cli"], "local_cli"),
                                      (["codex_cli", "claude_cli"], "local_cli")]:
                    with self.subTest(usable=usable), patch(
                        "semantic.subagent_bridge._subscription_cli_ready", side_effect=usable.__contains__
                    ):
                        result = preflight_snapshot(snap)
                        self.assertEqual(result["local_cli_harnesses"], usable)
                        self.assertEqual(result["recommended_track"], track)

    @patch("semantic.subagent_bridge._find_binary", return_value="synthetic-binary")
    @patch("semantic.subagent_bridge.subprocess.run")
    def test_only_verified_subscription_login_counts_as_ready(self, run, find_binary):
        claude = {"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty", "subscriptionType": "pro"}
        cases = [
            ("codex_cli", "", "Logged in using ChatGPT\n", 0, True),
            ("codex_cli", "", "Logged in using an API key", 0, False),
            ("codex_cli", "", "Not logged in", 1, False),
            ("claude_cli", json.dumps(claude), "", 0, True),
            ("claude_cli", json.dumps(dict(claude, authMethod="api_key")), "", 0, False),
            ("claude_cli", json.dumps(dict(claude, subscriptionType=None)), "", 0, False),
            ("claude_cli", json.dumps(dict(claude, apiProvider="bedrock")), "", 0, False),
            ("claude_cli", json.dumps(dict(claude, loggedIn=False)), "", 0, False),
            ("claude_cli", "unrecognized output", "", 0, False),
        ]
        for harness, stdout, stderr, code, expected in cases:
            with self.subTest(harness=harness, stdout=stdout, stderr=stderr):
                run.return_value = subprocess.CompletedProcess([], code, stdout, stderr)
                self.assertEqual(_subscription_cli_ready(harness), expected)
                args, kwargs = run.call_args
                self.assertEqual(args[0][1:], ["login", "status"] if harness == "codex_cli"
                                 else ["auth", "status", "--json"])
                self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
                self.assertGreater(kwargs["timeout"], 0)
        run.side_effect = subprocess.TimeoutExpired(["synthetic-binary"], 5)
        self.assertFalse(_subscription_cli_ready("codex_cli"))

    def test_default_packs_and_cli_strict_option_apply_through_both_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap, out = Path(tmp) / "snapshot", Path(tmp) / "eval"
            _write_snapshot(snap, [_make_canonical_session("mock", str(i), [_make_turn(1, "建立登记卡")])
                                   for i in range(18)])
            common = ["--snapshot", str(snap), "--output", str(out), "--judge-model", "mock"]
            for strict in (False, True):
                options = ["--max-items-per-shard", "1"] if strict else []
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(bridge_cli.main(["export-l2", *common, *options]), 0)
                l2 = json.loads((out / "l2_manifest.json").read_text())
                self.assertEqual(l2["cached_sessions"], 0)  # grouped checkpoints cannot satisfy 1:1
                self.assertEqual([sh["item_count"] for sh in l2["shards"]], [1] * 18 if strict else [3] * 6)
                for sh in l2["shards"]:
                    items = json.loads(Path(sh["input_path"]).read_text())["items"]
                    _receipt(sh, {it["item_id"]: _l2_reply(it) for it in items})
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(bridge_cli.main(["import-l2-export-l3", *common]), 0)
                l3 = json.loads((out / "l3_manifest.json").read_text())
                self.assertEqual(l3["cached_episodes"], 0)
                self.assertEqual([sh["item_count"] for sh in l3["shards"]], [1] * 18 if strict else [5, 5, 5, 3])
                for sh in l3["shards"]:
                    items = json.loads(Path(sh["input_path"]).read_text())["items"]
                    self.assertEqual(len({it["target_key"] for it in items}), len(items))
                    _receipt(sh, {it["item_id"]: _l3_reply(it) for it in items})
                self.assertEqual(import_l3_and_score(snap, out, judge_model="mock")["status"], "completed")

    def test_packet_soft_limit_uses_utf8_wire_bytes_and_long_item_stands_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap, out = Path(tmp) / "snapshot", Path(tmp) / "eval"
            texts = ["登记"] * 3 + ["报告" * 2500] + ["中文" * 130] * 5
            _write_snapshot(snap, [_make_canonical_session("mock", str(i), [_make_turn(1, text)])
                                   for i, text in enumerate(texts)])
            limit = 4400
            l2 = export_l2_shards(snap, out, judge_model="mock", soft_max_bytes=limit)
            self.assertEqual(sum(sh["item_count"] for sh in l2["shards"]), len(texts))
            self.assertTrue(any(sh["item_count"] > 1 for sh in l2["shards"]))
            oversized = []
            for sh in l2["shards"]:
                size = Path(sh["input_path"]).stat().st_size
                self.assertEqual(sh["needs_multi_read"], size > limit)
                if size > limit:
                    self.assertEqual(sh["item_count"], 1)
                    oversized.extend(sh["item_ids"])
            self.assertEqual(oversized, ["mock:3::r0::w0"])
            with self.assertRaises(ValueError):
                export_l2_shards(snap, out, judge_model="mock", max_items_per_shard=0)

    def test_gui_only_groups_short_gap_free_sessions_and_retries_in_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap, out = Path(tmp) / "snapshot", Path(tmp) / "eval"
            sessions = [_make_canonical_session("mock", str(i), [_make_turn(1, "写使用说明")]) for i in range(3)]
            sessions += [_make_canonical_session("mock", "long", [_make_turn(i, "补一条") for i in range(1, 8)]),
                         _make_canonical_session("mock", "gap", [_make_turn(1, "放一条"),
                                                 _make_turn(2, "", metadata_only=True), _make_turn(3, "再放一条")])]
            _write_snapshot(snap, sessions)
            stage = export_l2_shards(snap, out, judge_model="mock")
            pooled, = [sh for sh in stage["shards"] if sh["item_count"] > 1]
            items = json.loads(Path(pooled["input_path"]).read_text())["items"]
            self.assertEqual({item["target_key"] for item in items}, {"mock:0", "mock:1", "mock:2"})
            _receipt(pooled, {items[0]["item_id"]: _l2_reply(items[0])})
            for sh in stage["shards"]:
                if sh is pooled:
                    continue
                item, = json.loads(Path(sh["input_path"]).read_text())["items"]
                _receipt(sh, {item["item_id"]: _l2_reply(item)})
            retry = import_l2_and_export_l3(snap, out, judge_model="mock")
            self.assertEqual([sh["item_count"] for sh in retry["retry_shards"]], [1, 1])
            self.assertEqual({sh["item_ids"][0] for sh in retry["retry_shards"]}, {it["item_id"] for it in items[1:]})


class SubagentBridgeEndToEndTests(unittest.TestCase):
    def test_changed_run_rejects_old_receipts_at_each_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            snap, out = t / "snapshot", t / "eval"
            _write_snapshot(snap, [_make_canonical_session("mock", "one", [_make_turn(1, "起草标牌")])])
            first = export_l2_shards(snap, out, judge_model="alpha")
            old_l2, = first["shards"]
            item, = json.loads(Path(old_l2["input_path"]).read_text())["items"]
            _receipt(old_l2, {item["item_id"]: _l2_reply(item)})
            first_l3 = import_l2_and_export_l3(snap, out, judge_model="alpha")
            old_l3, = first_l3["shards"]
            group, = json.loads(Path(old_l3["input_path"]).read_text())["items"]
            _receipt(old_l3, {group["item_id"]: _l3_reply(group)})
            self.assertEqual(import_l3_and_score(snap, out, judge_model="alpha")["status"], "completed")

            _write_snapshot(snap, [_make_canonical_session("mock", "one", [_make_turn(1, "设计领用表")])])
            with self.assertRaises(ValueError):
                import_l2_and_export_l3(snap, out, judge_model="alpha")
            second = export_l2_shards(snap, out, judge_model="beta")
            self.assertEqual(second["cached_sessions"], 0)
            new_l2, = second["shards"]
            with self.assertRaises(ValueError):
                import_l3_and_score(snap, out, judge_model="alpha")
            self.assertEqual(import_l2_and_export_l3(snap, out, judge_model="beta")["status"], "needs_retry")
            Path(new_l2["output_path"]).write_bytes(Path(old_l2["output_path"]).read_bytes())
            rejection = import_l2_and_export_l3(snap, out, judge_model="beta")
            self.assertIn("binding", str(rejection["errors"]))
            new_item, = json.loads(Path(new_l2["input_path"]).read_text())["items"]
            _receipt(new_l2, {new_item["item_id"]: _l2_reply(new_item)})
            second_l3 = import_l2_and_export_l3(snap, out, judge_model="beta")
            new_l3, = second_l3["shards"]
            self.assertEqual(second_l3["cached_episodes"], 0)
            with self.assertRaises(ValueError):
                import_l3_and_score(snap, out, judge_model="alpha")
            Path(new_l3["output_path"]).write_bytes(Path(old_l3["output_path"]).read_bytes())
            reject_l3 = import_l3_and_score(snap, out, judge_model="beta")
            self.assertEqual(reject_l3["status"], "needs_retry")
            self.assertIn("binding", str(reject_l3["errors"]))
            group, = json.loads(Path(new_l3["input_path"]).read_text())["items"]
            results = {group["item_id"]: _l3_reply(group)}
            for key in ("run_id", "input_sha256", "judge_model", "prompt_sha256",
                        "snapshot_manifest_sha256", "spec_version", "stage", "shard_id"):
                with self.subTest(key=key):
                    _receipt({**new_l3, "binding": {**new_l3["binding"], key: "wrong"}}, results)
                    self.assertEqual(import_l3_and_score(snap, out, judge_model="beta")["status"], "needs_retry")
            # Removing the binding altogether must also fail.
            Path(new_l3["output_path"]).write_text(json.dumps(results))
            self.assertEqual(import_l3_and_score(snap, out, judge_model="beta")["status"], "needs_retry")
            _receipt(new_l3, results)
            packet = json.loads(Path(new_l3["input_path"]).read_text())
            packet["items"][0]["prompt"] += "changed"
            Path(new_l3["input_path"]).write_text(json.dumps(packet))
            with self.assertRaises(ValueError):
                import_l3_and_score(snap, out, judge_model="beta")

    def test_partial_execution_gaps_are_visible_in_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap, out = Path(tmp) / "snapshot", Path(tmp) / "eval"
            _write_snapshot(snap, [_make_canonical_session("mock", str(i), [_make_turn(1, "制作挂牌")])
                                   for i in range(3)])
            l2 = export_l2_shards(snap, out, judge_model="local")
            sh, = l2["shards"]
            items = json.loads(Path(sh["input_path"]).read_text())["items"]
            _receipt(sh, {it["item_id"]: _l2_reply(it) for it in items[:2]})
            retry = import_l2_and_export_l3(snap, out, judge_model="local")
            self.assertEqual(retry["valid_windows"], 2)
            self.assertEqual(retry["retry_shards"][0]["item_ids"], [items[2]["item_id"]])
            l3 = import_l2_and_export_l3(snap, out, judge_model="local", allow_partial=True)
            sh, = l3["shards"]
            item, missing = json.loads(Path(sh["input_path"]).read_text())["items"]
            _receipt(sh, {item["item_id"]: _l3_reply(item)})
            retry = import_l3_and_score(snap, out, judge_model="local")
            self.assertEqual(retry["status"], "needs_retry")
            self.assertEqual(retry["retry_shards"][0]["item_ids"], [missing["item_id"]])
            result = import_l3_and_score(snap, out, judge_model="local", allow_partial=True)
            report = json.loads((out / "score_report.json").read_text())
            self.assertEqual(result["status"], "partial")
            self.assertEqual(len(report["failed_sessions"]), 1)
            self.assertEqual(len(report["failed_episodes"]), 1)
            self.assertEqual(len(report["failed_items"]["l2"]), 1)
            self.assertEqual(len(report["failed_items"]["l3"]), 1)
            coverage = report["coverage"]["execution"]
            self.assertEqual(coverage["l2_failed_sessions"], 1)
            self.assertAlmostEqual(coverage["l2_failure_ratio"], 1 / 3)
            self.assertEqual(coverage["l3_failed_episodes"], 1)
            self.assertEqual(coverage["l3_execution_gap_ratio"], 0.5)
            self.assertAlmostEqual(coverage["gap_ratio"], 2/3)
            self.assertTrue(report["coverage"]["execution_degraded"])
            self.assertEqual(report["composite"]["graduation_status"], "execution_degraded_unscored")
            self.assertIsNone(report["composite"]["final_score_pct"])
            self.assertFalse(report["sampling"]["filtered_run"])
            self.assertEqual(report["sampling"]["sampling_design_version"], 5)
            self.assertEqual(report["sampling"]["episodes"]["unit"], "decision_point")
            self.assertEqual(report["sampling"]["episodes"]["max_decisions"], 555)
            package = json.loads((out / "anonymous_submission.json").read_text())
            exported_coverage = package["capability_profile"]["coverage"]
            self.assertEqual(package["submission_meta"]["bench_versions"]["sampling_design_version"], 5)
            self.assertNotIn("sampling_design_version", exported_coverage["sampling"])
            self.assertEqual(exported_coverage["execution"], coverage)
            self.assertEqual(exported_coverage["execution_status"], "partial")
            self.assertNotIn("slices", package)
            self.assertEqual(audit_submission_privacy(package), [])

    def test_episode_limit_and_full_propagate_from_export_to_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "snapshot"
            _write_snapshot(snap, [_make_canonical_session("mock", str(i), [_make_turn(1, "制作挂牌")])
                                   for i in range(3)])
            for full, expected in ((False, 1), (True, 3)):
                out = Path(tmp) / str(full)
                l2 = export_l2_shards(snap, out, judge_model="local", max_episodes=1, force_full=full)
                for sh in l2["shards"]:
                    items = json.loads(Path(sh["input_path"]).read_text())["items"]
                    _receipt(sh, {it["item_id"]: _l2_reply(it) for it in items})
                l3 = import_l2_and_export_l3(snap, out, judge_model="local")
                self.assertEqual(l3["complete_sessions"], 3)
                self.assertEqual(sum(sh["item_count"] for sh in l3["shards"]), expected)
                for sh in l3["shards"]:
                    items = json.loads(Path(sh["input_path"]).read_text())["items"]
                    _receipt(sh, {it["item_id"]: _l3_reply(it) for it in items})
                result = import_l3_and_score(snap, out, judge_model="local")
                self.assertEqual(result["composite"]["total_valid_checks"], 2 * expected)
                rows = [json.loads(row) for row in (out / "l3_judgements.jsonl").read_text().splitlines()]
                judged = [ep for row in rows for ep in row["episodes"]]
                self.assertEqual([ep["inclusion_weight"] for ep in judged], [3 / expected] * expected)
                self.assertEqual([ep["session_inclusion_probability"] for ep in judged], [1.0] * expected)
                self.assertEqual([ep["conditional_inclusion_probability"] for ep in judged], [expected / 3] * expected)

    def test_partial_or_missing_dimension_never_turns_into_zero_score_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            for degraded in (False, True):
                t = Path(tmp) / str(degraded)
                snap, out = t / "snap", t / "eval"
                sessions = [_make_canonical_session("codex", "one", [_make_turn(1, "请写登记说明")])]
                if degraded:
                    sessions.extend(_make_canonical_session("mock", k, [_make_turn(1, "", metadata_only=True)])
                                    for k in ("two", "three"))
                _write_snapshot(snap, sessions)
                l2 = export_l2_shards(snap, out, judge_model="local", session_ids={"one"})
                sh, = l2["shards"]
                item, = json.loads(Path(sh["input_path"]).read_text())["items"]
                _receipt(sh, {item["item_id"]: _l2_reply(item)})
                l3 = import_l2_and_export_l3(snap, out, judge_model="local")
                sh, = l3["shards"]
                item, = json.loads(Path(sh["input_path"]).read_text())["items"]
                _receipt(sh, {item["item_id"]: _l3_reply(item)})
                with contextlib.redirect_stdout(io.StringIO()):
                    code = bridge_cli.main(["import-l3-score", "--snapshot", str(snap), "--output", str(out),
                                            "--judge-model", "local", "--build-html"])
                self.assertEqual(code, 0)
                report = json.loads((out / "score_report.json").read_text())
                if degraded:
                    self.assertIsNone(report["composite"]["final_score_pct"])
                else:
                    self.assertGreater(report["composite"]["final_score_pct"], 0)
                    self.assertEqual(report["composite"]["graduation_status"], "provisional_partial_coverage")
                self.assertEqual(report["coverage"]["capture_degraded"], degraded)
                self.assertTrue(report["sampling"]["filtered_run"])
                html = (out / "else-human-bench-report.html").read_text()
                self.assertNotIn('class="big-score">0.0', html)
                self.assertNotIn("当前处于<strong>AI 协作入门者", html)
                self.assertNotIn("主力客户端的得分全部落在窄带内", html)

    def test_gui_restores_packet_scoped_short_ids_across_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap, out = Path(tmp) / "snap", Path(tmp) / "eval"
            _write_snapshot(snap, [_make_canonical_session("mock", "case", [_make_turn(1, "起草样条"),
                                                                           _make_turn(2, "请保留方案二")])])
            l2 = export_l2_shards(snap, out, judge_model="test")
            shard, = l2["shards"]
            item, = json.loads(Path(shard["input_path"]).read_text())["items"]
            reply = _l2_reply(item)
            reply["episodes"][0]["events"].append({"event_type": "decision_fork", "target": "方案二",
                                                   "turn_indices": [2], "evidence_note": "选中方案"})
            _receipt(shard, {item["item_id"]: reply})
            stage = import_l2_and_export_l3(snap, out, judge_model="test")
            self.assertEqual(len(stage["shards"]), 2)
            episode, = json.loads((out / "l2_episodes.jsonl").read_text())["episodes"]
            full_ids = {q["candidate_id"] for q in episode["candidate_checks"]}
            self.assertEqual(len(full_ids), 3)
            for index, sh in enumerate(stage["shards"]):
                wire = Path(sh["input_path"]).read_text()
                group, = json.loads(wire)["items"]
                expected = [f"C{i + 1}" for i in range(len(group["candidates"]))]
                self.assertEqual([c["candidate_id"] for c in group["candidates"]], expected)
                self.assertTrue(all(uid not in wire for uid in full_ids))
                prompt_file = Path(sh["worker_prompt_path"])
                prompt = prompt_file.read_text()
                for candidate in group["candidates"]:
                    self.assertIn(f"- **{candidate['check_id']}（", prompt)
                self.assertNotIn("- **D5-C2（", prompt)
                self.assertIn("EXCLUDED_MODEL_ONLY", prompt)
                reply = _l3_reply(group)
                if index == 0:
                    prompt_file.write_text(prompt + "extra unbound instructions")
                    with self.assertRaisesRegex(ValueError, "worker rules were modified"):
                        import_l3_and_score(snap, out, judge_model="test")
                    prompt_file.write_text(prompt)
                    for check in reply["checks"]:
                        for field in ("check_id", "event_type", "target"):
                            del check[field]
                _receipt(sh, {group["item_id"]: reply})
            result = import_l3_and_score(snap, out, judge_model="test")
            self.assertEqual(result["status"], "completed")
            judged = json.loads((out / "l3_judgements.jsonl").read_text())["episodes"]
            self.assertEqual([point["decision_cutoff"] for point in judged], [1, 2])
            self.assertEqual({point["source_ep_uid"] for point in judged}, {episode["ep_uid"]})
            self.assertEqual({q["candidate_id"] for point in judged for k in ("checks", "not_triggered", "excluded_model_only")
                              for q in point[k]}, full_ids)

    def test_existing_full_rubric_shard_can_complete_after_upgrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap, out = Path(tmp) / "snap", Path(tmp) / "eval"
            _write_snapshot(snap, [_make_canonical_session("mock", "case", [_make_turn(1, "起草样条")])])
            l2, = export_l2_shards(snap, out, judge_model="test")["shards"]
            item, = json.loads(Path(l2["input_path"]).read_text())["items"]
            _receipt(l2, {item["item_id"]: _l2_reply(item)})
            l2_path = out / "l2_manifest.json"
            old_manifest = json.loads(l2_path.read_text())
            del old_manifest["max_decisions"]
            l2_path.write_text(json.dumps(old_manifest))
            with patch("semantic.subagent_bridge._binding",
                       side_effect=lambda *args, **kwargs: _binding(*args, compact=False)):
                stage = import_l2_and_export_l3(snap, out, judge_model="test")
            self.assertEqual(stage["sampling_meta"]["episodes"]["unit"], "work_arc")
            legacy, = stage["shards"]
            l3_path = out / "l3_manifest.json"
            packet_path = Path(legacy["input_path"])
            packet = json.loads(packet_path.read_text())
            for entry in (stage, legacy, packet):
                del entry["binding"]["selection_sha256"]
            l3_path.write_text(json.dumps(stage))
            packet_path.write_text(json.dumps(packet))
            self.assertNotIn("worker_prompt_path", legacy)
            group, = json.loads(Path(legacy["input_path"]).read_text())["items"]
            incomplete = _l3_reply(group)
            del incomplete["checks"][0]["target"]
            _receipt(legacy, {group["item_id"]: incomplete})
            self.assertEqual(import_l3_and_score(snap, out, judge_model="test")["status"], "needs_retry")
            _receipt(legacy, {group["item_id"]: _l3_reply(group)})
            self.assertEqual(import_l3_and_score(snap, out, judge_model="test")["status"], "completed")

    def test_gui_capped_sample_keeps_weight_and_binding_through_readback(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap, out = Path(tmp) / "snap", Path(tmp) / "eval"
            _write_snapshot(snap, [_make_canonical_session("mock", "case", [_make_turn(1, "起草样条"),
                                                                           _make_turn(2, "请保留方案二")])])
            l2 = export_l2_shards(snap, out, judge_model="test", max_decisions=1)
            sh, = l2["shards"]
            item, = json.loads(Path(sh["input_path"]).read_text())["items"]
            reply = _l2_reply(item)
            reply["episodes"][0]["events"].append({"event_type": "decision_fork", "target": "方案二",
                                                   "turn_indices": [2], "evidence_note": "选中方案"})
            _receipt(sh, {item["item_id"]: reply})
            first = import_l2_and_export_l3(snap, out, judge_model="test")
            repeated = import_l2_and_export_l3(snap, out, judge_model="test")
            self.assertEqual(first["binding"], repeated["binding"])
            self.assertEqual(first["episode_weights"], repeated["episode_weights"])
            self.assertEqual(first["ep_meta"], repeated["ep_meta"])
            self.assertEqual(first["sampling_meta"]["episodes"]["eligible_episodes"], 2)
            self.assertEqual(first["sampling_meta"]["episodes"]["selected_episodes"], 1)
            unit_id, = repeated["episode_weights"]
            self.assertEqual(repeated["episode_weights"][unit_id], 2.0)
            sh, = repeated["shards"]
            point, = json.loads(Path(sh["input_path"]).read_text())["items"]
            self.assertEqual(point["item_id"], unit_id)
            _receipt(sh, {point["item_id"]: _l3_reply(point)})
            self.assertEqual(import_l2_and_export_l3(snap, out, judge_model="test")["binding"], first["binding"])
            l3_path = out / "l3_manifest.json"
            repeated["episode_weights"][unit_id] = 1.0
            serialized = l3_path.read_text()
            l3_path.write_text(json.dumps(repeated))
            with self.assertRaisesRegex(ValueError, "does not match"):
                import_l3_and_score(snap, out, judge_model="test")
            l3_path.write_text(serialized)
            result = import_l3_and_score(snap, out, judge_model="test")
            self.assertEqual(result["status"], "completed")
            record, = json.loads((out / "l3_judgements.jsonl").read_text())["episodes"]
            self.assertEqual(record["ep_uid"], unit_id)
            self.assertEqual(record["inclusion_weight"], 2.0)
            self.assertEqual(record["conditional_inclusion_probability"], 0.5)

    def test_gui_partial_decision_preserves_other_point_in_same_arc(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap, out = Path(tmp) / "snap", Path(tmp) / "eval"
            _write_snapshot(snap, [_make_canonical_session("mock", "case", [
                _make_turn(1, "请起草牌面", "稍后核验。"), _make_turn(2, "看到破损后暂停。", "下单失败")])])
            l2 = export_l2_shards(snap, out, judge_model="local")
            sh, = l2["shards"]
            item, = json.loads(Path(sh["input_path"]).read_text())["items"]
            response = _l2_reply(item)
            ep, = response["episodes"]
            ep["events"][0]["evidence_note"] = "破损后暂停"
            ep["events"].append({"event_type": "decision_fork", "target": "校样",
                                 "turn_indices": [2], "evidence_note": "暂停"})
            _receipt(sh, {item["item_id"]: response})
            l3 = import_l2_and_export_l3(snap, out, judge_model="local")
            self.assertEqual(l3["scorable_uncached_episodes"], 2)
            self.assertEqual(l3["decision_work_items"], 2)
            first, _ = l3["shards"]
            packet = json.loads(Path(first["input_path"]).read_text())
            self.assertNotIn("破损", json.dumps(packet, ensure_ascii=False))
            group, = packet["items"]
            _receipt(first, {group["item_id"]: _l3_reply(group)})
            retry = import_l3_and_score(snap, out, judge_model="local")
            self.assertEqual(retry["status"], "needs_retry")
            self.assertEqual(retry["valid_episodes"], 1)
            self.assertEqual(len(retry["retry_shards"]), 1)
            Path(first["output_path"]).unlink()  # The validated decision survives loss of the worker receipt.
            final = import_l3_and_score(snap, out, judge_model="local", allow_partial=True)
            self.assertEqual(final["execution_coverage"]["l3_completed_episodes"], 1)
            self.assertEqual(final["execution_coverage"]["l3_failed_episodes"], 1)
            self.assertEqual(final["composite"]["total_valid_checks"], 2)
            report = json.loads((out / "score_report.json").read_text())
            failure, = report["failed_episodes"]
            self.assertEqual(failure["decision_cutoff"], 2)

    def test_canary_export_score_and_sqlite_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            odir = t / "eval"
            ccache = t / "canary.sqlite"
            model = "gemini-4-neon:subagent"

            exp = export_canary_pack(odir, judge_model=model, canary_cache_path=ccache)
            self.assertFalse(exp["cached"])
            self.assertEqual(exp["l2_case_count"], 19)
            self.assertEqual(exp["l3_case_count"], 18)

            # Build gold subagent outputs for all 20 synthetic cases
            suite, _sha = load_canary_suite()
            l2_out = {}
            l3_out = {}
            for case in suite["cases"]:
                cid = case["case_id"]
                view, _main = build_canary_case_view(case)
                gep = case["gold_l2_episodes"][0]
                l2_out[cid] = {
                    "episodes": [
                        {
                            "u_start": 1,
                            "u_end": len(view.turns),
                            "stage": gep["stage"],
                            "is_sim": False,
                            "goal_summary": gep["goal_summary"],
                            "events": list(gep["events"]),
                        }
                    ]
                }
                cands = build_candidate_checks(view, gep)
                exp_map = {e["check_id"]: e for e in case["expected_l3"]}
                checks = []
                for cand in cands:
                    chk_id = cand["check_id"]
                    ev_turns = cand["event_turn_indices"] or [1]
                    if chk_id in exp_map:
                        verdict = exp_map[chk_id]["expected_verdicts"][0]
                        default_attr = "model_only_uncredited" if verdict == "EXCLUDED_MODEL_ONLY" else "human_authored"
                        attr = (exp_map[chk_id].get("expected_attributions") or [default_attr])[0]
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
                            "reason": "合成测试判定",
                        }
                    )
                l3_out[cid] = {"checks": checks}

            l2_shard, = exp["l2_shards"]
            l3_shard, = exp["l3_shards"]
            self.assertEqual(l2_shard["item_count"], exp["l2_case_count"])
            self.assertGreaterEqual(l3_shard["item_count"], exp["l3_case_count"])
            _receipt(l2_shard, {iid: l2_out[iid] for iid in l2_shard["item_ids"]})
            out = {}
            for item in json.loads(Path(l3_shard["input_path"]).read_text())["items"]:
                iid = item["item_id"]
                case_id = iid.split("::at:")[0]
                gold = {c["check_id"]: c for c in l3_out[case_id]["checks"]}
                out[iid] = {"checks": [{**gold[c["check_id"]], "target": c["target"], "candidate_id": c["candidate_id"]}
                                       for c in item["candidates"]]}
            _receipt(l3_shard, out)

            scored = score_canary_pack(odir, judge_model=model, canary_cache_path=ccache)
            self.assertTrue(scored["passed"])
            self.assertEqual(scored["calibration_status"], "calibrated")
            self.assertEqual(scored["l3_canary"]["leniency_bias"], 0.0)

            # Second export-canary must hit SQLite cache immediately!
            exp2 = export_canary_pack(odir, judge_model=model, canary_cache_path=ccache)
            self.assertTrue(exp2["cached"])
            self.assertEqual(exp2["calibration_status"], "calibrated")

            # A delayed result for a prior calibration must not badge the active run as calibrated.
            latest = export_canary_pack(odir, judge_model=model, canary_cache_path=None)
            self.assertNotEqual(latest["run_id"], scored["run_id"])
            canned_output = odir / "canary" / "canary_result.json"
            canned_output.write_text(json.dumps(scored))
            with self.assertRaises(ValueError):
                score_canary_pack(odir, judge_model=model, canary_cache_path=None)
            snap = t / "current-snapshot"
            _write_snapshot(snap, [_make_canonical_session("mock", "1", [_make_turn(1, "合成挂牌")])])
            packet, = export_l2_shards(snap, odir, judge_model=model)["shards"]
            item, = json.loads(Path(packet["input_path"]).read_text())["items"]
            _receipt(packet, {item["item_id"]: _l2_reply(item)})
            packet, = import_l2_and_export_l3(snap, odir, judge_model=model)["shards"]
            item, = json.loads(Path(packet["input_path"]).read_text())["items"]
            _receipt(packet, {item["item_id"]: _l3_reply(item)})
            import_l3_and_score(snap, odir, judge_model=model)
            report = json.loads((odir / "score_report.json").read_text())
            self.assertEqual(report["routing"]["calibration_status"], "skipped")

    def test_full_l2_l3_retry_checkpoint_and_submission_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            snap = t / "snap"
            odir = t / "eval"
            model = "gemini-4-neon:subagent"

            sessions = [
                _make_canonical_session(
                    "codex",
                    "sess-001",
                    [
                        _make_turn(1, "请给计费模块加单测，红线是不要改原有公开 API，完成后跑 pytest 给我看。"),
                        _make_turn(2, "我逐条看了 diff 和测试全绿，可以提交了。"),
                    ],
                    started_at="2026-08-10T12:00:00+08:00",
                ),
                _make_canonical_session(
                    "private_corp_client",
                    "sess-002",
                    [
                        _make_turn(1, "帮我写个周报草稿，面向管理层，重点放本周交付风险与下周里程碑。"),
                    ],
                    started_at="2026-09-12T12:00:00+08:00",
                ),
            ]
            raw_tel = {
                "l1_revision": 3,
                "metrics_revision": 3,
                "window": {"since_inclusive": "2026-01-01T00:00:00+08:00", "until_exclusive": None},
                "M1": {
                    "active_days": 12,
                    "active_span": ["2026-08-10", "2026-09-12"],
                    "session_counts": {
                        "all_human_sessions_count": 2,
                        "by_client": {"codex": 1, "private_corp_client": 1},
                    },
                    "total_human_turns": 3,
                    "priced_subtotal_usd": 4.2,
                    "token_usage": {
                        "total": {"total_tokens": 10000, "priced_tokens": 10000, "unpriced_tokens": 0},
                        "by_model": [{"model_id": "openai/gpt-5.6-sol", "native_tokens": 10000}],
                    },
                },
                "M2": {"native_runs": {"total": {"exact": {"runs": 2, "human_inputs": 3, "mean_observed_steps_per_input": 4.0}}}},
                "M3": {
                    "workspaces_count": 2,
                    "repeated_workspaces_count": 1,
                    "workspaces": {"/Users/alice/super-secret-repo": 2},
                    "material_session_counts": {"backend_code": 1, "docs_content": 1},
                },
                "M4": {"interleaved_session_count": 1, "interleaved_session_ratio": 0.5, "typical_concurrent_agents": 1},
                "M5": {"asset_maintenance_count": {"unique_paths": 3, "file_write_operations": 5, "sessions": 1}},
            }
            _write_snapshot(snap, sessions, raw_telemetry=raw_tel)

            # Step 1: export L2 shards
            m_l2 = export_l2_shards(snap, odir, judge_model=model, target_workers=2)
            self.assertEqual(m_l2["total_work_items"], 2)
            self.assertEqual(m_l2["cached_sessions"], 0)

            # Write 1 valid L2 and 1 intentionally broken L2 (missing turn 2!) to test retry path
            for sp in m_l2["shards"]:
                sd = json.loads(Path(sp["input_path"]).read_text(encoding="utf-8"))
                out = {}
                for it in sd["items"]:
                    if "sess-001" in it["item_id"]:
                        # Broken: only covers turn 1, omits turn 2
                        out[it["item_id"]] = {
                            "episodes": [
                                {
                                    "u_start": 1,
                                    "u_end": 1,
                                    "stage": "S2",
                                    "is_sim": False,
                                    "goal_summary": "漏了第2轮",
                                    "events": [],
                                }
                            ]
                        }
                    else:
                        out[it["item_id"]] = {
                            "episodes": [
                                {
                                    "u_start": 1,
                                    "u_end": 1,
                                    "stage": "S2",
                                    "is_sim": False,
                                    "goal_summary": "写管理层周报",
                                    "events": [
                                        {
                                            "event_type": "framing_request",
                                            "turn_indices": [1],
                                            "target": "周报草稿",
                                            "evidence_note": "明确受众与重点",
                                        }
                                    ],
                                }
                            ]
                        }
                _receipt(sp, out)

            res_retry = import_l2_and_export_l3(snap, odir, judge_model=model)
            self.assertEqual(res_retry["status"], "needs_retry")
            self.assertEqual(res_retry["valid_windows"], 1)
            self.assertEqual(len(res_retry["retry_shards"]), 1)

            # Fix the failed window via retry_out_000.json
            rshard = res_retry["retry_shards"][0]
            rsd = json.loads(Path(rshard["input_path"]).read_text(encoding="utf-8"))
            self.assertIn("validation_feedback", rsd["items"][0])
            iid = rsd["items"][0]["item_id"]
            _receipt(rshard,
                    {
                        iid: {
                            "episodes": [
                                {
                                    "u_start": 1,
                                    "u_end": 2,
                                    "stage": "S2",
                                    "is_sim": False,
                                    "goal_summary": "补单测并核验提交",
                                    "events": [
                                        {
                                            "event_type": "framing_request",
                                            "turn_indices": [1],
                                            "target": "计费模块",
                                            "evidence_note": "要求加单测并跑pytest",
                                        },
                                        {
                                            "event_type": "constrained_change",
                                            "turn_indices": [1],
                                            "target": "计费模块",
                                            "evidence_note": "红线不改公开API",
                                        },
                                        {
                                            "event_type": "delivery_or_release_gate",
                                            "turn_indices": [2],
                                            "target": "计费模块",
                                            "evidence_note": "看diff测试全绿提交",
                                        },
                                    ],
                                }
                            ]
                        }
                    },
            )

            res_l3 = import_l2_and_export_l3(snap, odir, judge_model=model)
            self.assertEqual(res_l3["status"], "ready_for_l3")
            self.assertEqual(res_l3["complete_sessions"], 2)
            self.assertEqual(res_l3["scorable_uncached_episodes"], 3)

            # Provide 1 broken L3 (invalid actor_attribution) + 1 valid L3 to verify L3 retry path
            for sp in res_l3["shards"]:
                sd = json.loads(Path(sp["input_path"]).read_text(encoding="utf-8"))
                out = {}
                for it in sd["items"]:
                    eid = it["item_id"]
                    cands = it["candidates"]
                    checks = []
                    for c in cands:
                        bad = ("sess-002" in eid) and (c["check_id"] == "D1-C2")
                        checks.append(
                            {
                                "candidate_id": c["candidate_id"],
                                "check_id": c["check_id"],
                                "event_type": c["event_type"],
                                "verdict": "STRONG",
                                "target": c["target"],
                                "actor_attribution": "not_applicable" if bad else "human_authored",
                                "evidence_turns": c["event_turn_indices"] or [1],
                                "reason": "清晰扎实",
                            }
                        )
                    out[eid] = {"checks": checks}
                _receipt(sp, out)

            l3_retry = import_l3_and_score(snap, odir, judge_model=model, host_harness="antigravity")
            self.assertEqual(l3_retry["status"], "needs_retry")
            self.assertEqual(len(l3_retry["retry_shards"]), 1)

            # Fix the broken L3 item
            r3 = l3_retry["retry_shards"][0]
            r3_sd = json.loads(Path(r3["input_path"]).read_text(encoding="utf-8"))
            eid_bad = r3_sd["items"][0]["item_id"]
            fixed_checks = [
                {
                    "candidate_id": c["candidate_id"],
                    "check_id": c["check_id"],
                    "event_type": c["event_type"],
                    "verdict": "STRONG",
                    "target": c["target"],
                    "actor_attribution": "human_authored",
                    "evidence_turns": c["event_turn_indices"] or [1],
                    "reason": "明确受众与交付重点",
                }
                for c in r3_sd["items"][0]["candidates"]
            ]
            _receipt(r3, {eid_bad: {"checks": fixed_checks}})

            done = import_l3_and_score(snap, odir, judge_model=model, host_harness="antigravity")
            self.assertEqual(done["status"], "completed")
            sub_path = Path(done["anonymous_submission_path"])
            self.assertTrue(sub_path.is_file())

            sub_data = json.loads(sub_path.read_text(encoding="utf-8"))
            self.assertEqual(sub_data["submission_meta"]["schema_version"], SUBMISSION_SCHEMA_VERSION)
            self.assertEqual(sub_data["judge_calibration"]["execution_mode"], "host_subagent")
            self.assertEqual(sub_data["judge_calibration"]["host_harness"], "antigravity")
            self.assertEqual(sub_data["judge_calibration"]["l3_model"], "other")
            self.assertEqual(sub_data["telemetry_m_summary"]["M1"]["clients_present"], ["codex", "other"])
            self.assertEqual(sub_data["telemetry_m_summary"]["M1"]["by_client"], {
                "codex": {"sessions": 1, "human_turns": None},
                "other": {"sessions": 1, "human_turns": None},
            })
            self.assertEqual(sub_data["submission_meta"]["observation_window"], {
                "since_month": "2026-01", "until_month": None, "observed_span_days": 34,
            })
            self.assertNotIn("slices", sub_data)
            # Secret path/title/workspace must NEVER appear anywhere in anonymous_submission.json!
            raw_sub = sub_path.read_text(encoding="utf-8")
            for secret in ("alice", "secret-project", "super-secret-repo", "Secret private title", "sess-001", "周报草稿"):
                self.assertNotIn(secret, raw_sub)
            self.assertEqual(audit_submission_privacy(sub_data), [])

            # Also verify dynamic user-agnostic HTML report generation works cleanly!
            html_out = odir / "report.html"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = build_report.main(
                    ["--eval-dir", str(odir), "--snapshot", str(snap), "--html-out", str(html_out)]
                )
            self.assertEqual(rc, 0)
            html_text = html_out.read_text(encoding="utf-8")
            self.assertIn("host_subagent", html_text)
            self.assertIn("2026-08 – 2026-09", html_text)
            # Ensure no hardcoded founder prose leaks into generic user reports
            self.assertNotIn("双语稿件与封面素材", html_text)
            self.assertNotIn("3 月 – 11 月", html_text)

            # Verify SQLite checkpoint cache: re-running export-l2 now produces 0 uncached work items!
            m_l2_cached = export_l2_shards(snap, odir, judge_model=model)
            self.assertEqual(m_l2_cached["cached_sessions"], 2)
            self.assertEqual(m_l2_cached["total_work_items"], 0)



class PrivacyAuditAndUploaderTests(unittest.TestCase):
    def test_anonymous_slices_preserve_weights_and_full_capture_gates(self):
        from semantic.scoring import aggregate_scores

        l2, l3, raw = [], [], []
        ids = ["D1-C1", "D2-C1", "D3-C1", "D4-C1", "D5-C1"]
        for i in range(10):
            turn = _make_turn(1, "合成测试")
            sid = f"unpublished-fixture-{i}"
            raw.append(_make_canonical_session("codex", sid, [turn]))
            skey = ["codex", sid]
            l2.append({"session_key": skey, "total_turns": 1,
                       "episodes": [{"u_start": 1, "u_end": 1, "stage": "S2", "events": []}]})
            checks = [{"check_id": cid, "target": "样张", "actor_attribution": "human_authored",
                       "verdict": "STRONG" if i < 5 else "FAIL"} for cid in ids]
            l3.append({"session_key": skey, "episodes": [{"ep_uid": sid,
                        "inclusion_weight": 3 if i < 5 else 1, "checks": checks}]})
        for degraded in (False, True):
            report = aggregate_scores(l2, l3, capture_degraded_override=degraded)
            pkg = build_anonymous_submission(report, l2, l3, canonical_sessions=raw)
            self.assertNotIn("unpublished-fixture", json.dumps(pkg))
            for strata in pkg["slices"].values():
                for slice_ in strata.values():
                    self.assertEqual(slice_["valid_checks"], 50)
                    self.assertEqual(slice_["dimensions"]["D1"]["score_pct"], 75)
                    self.assertEqual(slice_["raw_score_pct"], None if degraded else 75)
                    self.assertEqual(slice_["coverage"]["capture_degraded"], degraded)
        raw.append(_make_canonical_session("codex", "unpublished-index", [
            _make_turn(i, "", metadata_only=True) for i in range(20)]))
        pkg = build_anonymous_submission(aggregate_scores(l2, l3), l2, l3, canonical_sessions=raw)
        slice_ = pkg["slices"]["by_client"]["codex"]
        self.assertIsNone(slice_["raw_score_pct"])
        self.assertAlmostEqual(slice_["coverage"]["snapshot_gap_ratio"], 2/3)
        self.assertEqual(slice_["coverage"]["snapshot_sessions"], 11)
        self.assertEqual(slice_["coverage"]["l2_completed_sessions"], 10)
        self.assertEqual(audit_submission_privacy(pkg), [])

    def test_submission_snapshot_identity_and_legacy_unbound_context(self):
        from semantic.context_builder import load_snapshot_sessions
        from semantic.scoring import aggregate_scores

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a, b, out = t / "A", t / "B", t / "report"
            out.mkdir()
            record = _make_canonical_session("codex", "private-pair-A", [_make_turn(1, "虚构输入")])
            _write_snapshot(a, [record], {"M1": {"active_days": 1}})
            other = _make_canonical_session("codex", "private-pair-B", [_make_turn(1, "另一条虚构输入")])
            _write_snapshot(b, [other], {"M1": {"active_days": 7}})
            _, _, identity = load_snapshot_sessions(a)
            report = aggregate_scores([], [], manifest_sha256=identity)
            (out / "score_report.json").write_text(json.dumps(report))
            (out / "l2_episodes.jsonl").write_text("")
            (out / "l3_judgements.jsonl").write_text("")
            original, payload_path = build_and_save_submission(out, snapshot_dir=a)
            self.assertEqual(original["telemetry_m_summary"]["M1"]["active_days"], 1)
            original_bytes = payload_path.read_bytes()
            with self.assertRaises(ValueError):
                build_and_save_submission(out, snapshot_dir=b)
            self.assertEqual(payload_path.read_bytes(), original_bytes)
            report.update(scoring_version="2.4", snapshot_manifest_sha256="untracked")
            (out / "score_report.json").write_text(json.dumps(report))
            legacy, _ = build_and_save_submission(out, snapshot_dir=b)
            self.assertFalse(legacy["telemetry_m_summary"].get("M1", {}).get("active_days"))
            self.assertFalse(legacy["slices"]["by_month"])
            self.assertNotIn("private-pair", json.dumps(legacy))

    def test_hostile_privacy_audit_catches_all_leak_vectors(self) -> None:
        base = {
            "submission_meta": {"submission_id": "123e4567-e89b-12d3-a456-426614174000"},
            "clean": {"score": 71.5},
        }
        self.assertEqual(audit_submission_privacy(base), [])

        leaks = [
            {**base, "reason": "some judge reason"},
            {**base, "nested": {"workspace": "/tmp/x"}},
            {**base, "nested": {"val": "/Users/bob/code"}},
            {**base, "nested": {"val": "C:\\Users\\bob\\proj"}},
            {**base, "nested": {"val": "contact bob@example.com"}},
            {**base, "nested": {"val": "raw id 123e4567-e89b-12d3-a456-426614174000"}},
            {**base, "nested": {"val": "A" * 150}},
        ]
        for ident in ("candidate_id", "candidate_ids", "ep_uid", "item_id", "run_id", "shard_id", "input_sha256",
                      "snapshot_manifest_sha256", "prompt_sha256", "binding"):
            leaks.append({**base, "coverage": {"sample": [{ident: "a" * 64}]}})
        for bad in leaks:
            violations = audit_submission_privacy(bad)
            self.assertTrue(len(violations) >= 1, f"Expected privacy violation for {bad}")

    def test_legacy_submission_remains_local(self):
        payload = {"submission_meta": {"schema_version": "1.0",
                                       "submission_id": "123e4567-e89b-12d3-a456-426614174000"}}
        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.build_opener") as opener, \
                contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / "anonymous_submission.json"
            path.write_text(json.dumps(payload))
            args = ["--file", str(path), "--endpoint", "https://collector.example/v1/submissions"]
            self.assertEqual(submit_anonymous.main(args + ["--dry-run"]), 0)
            with self.assertRaisesRegex(ValueError, "current research submission"):
                submit_anonymous.main(args + ["--confirm-upload"])
            opener.assert_not_called()


class SkillBundleSanityTests(unittest.TestCase):
    def test_skill_files_exist_valid_frontmatter_and_zero_private_leaks(self) -> None:
        skill_md = ROOT / "skills" / "else-human-bench" / "SKILL.md"
        l2_ref = ROOT / "skills" / "else-human-bench" / "references" / "l2_worker_prompt.md"
        l3_ref = ROOT / "skills" / "else-human-bench" / "references" / "l3_worker_prompt.md"
        for p in (skill_md, l2_ref, l3_ref):
            self.assertTrue(p.is_file(), f"Missing skill file: {p}")

        text = skill_md.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("---\n"))
        self.assertIn("name: else-human-bench", text)
        self.assertIn("唯一交互门", text)
        self.assertIn("--record-consent share_and_poster", text)
        self.assertIn("--record-consent local_only", text)
        self.assertLess(text.index("--record-consent"), text.index('"$PY" -B else-human-bench'))
        self.assertIn("--confirm-upload", text)
        self.assertIn("--withdraw", text)
        self.assertIn("flash_lite", text)  # Explicit empirical guardrail banning ultra-lite L2

        combined = "\n".join(p.read_text(encoding="utf-8") for p in (skill_md, l2_ref, l3_ref))
        for pat in ("/Users/", "C:\\Users\\", "/home/"):
            self.assertNotIn(pat.lower(), combined.lower(), f"Personal path leak in skill bundle: {pat}")


if __name__ == "__main__":
    unittest.main()
