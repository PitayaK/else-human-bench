import hashlib
import json
import os
import tempfile
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from semantic.scoring import aggregate_scores
from semantic.context_builder import load_snapshot_sessions
from semantic.submission import (
    _get_install_dedup_hash,
    audit_submission_privacy,
    build_and_save_submission,
    build_research_submission,
    render_submission_preview,
)


class ResearchExportTests(unittest.TestCase):
    def _write_synthetic_evaluation(self, root, raw_telemetry):
        snap = root / "snapshot"
        snap.mkdir()
        (snap / "canonical_sessions.jsonl").write_text("", encoding="utf-8")
        (snap / "manifest.json").write_text('{"files": {}}', encoding="utf-8")
        (snap / "raw_telemetry.json").write_text(json.dumps(raw_telemetry), encoding="utf-8")
        report = aggregate_scores([], [], manifest_sha256=load_snapshot_sessions(snap)[2])
        (root / "score_report.json").write_text(json.dumps(report), encoding="utf-8")
        for name in ("l2_episodes.jsonl", "l3_judgements.jsonl"):
            (root / name).write_text("", encoding="utf-8")
        return snap

    def test_exact_weighted_tiers_and_event_counts_without_private_details(self):
        session_key = ["codex", "synthetic-session-marker"]
        events = [
            {"event_type": "decision_fork", "target": "synthetic-private-target"},
            {"event_type": "decision_fork", "target": "synthetic-other-target"},
        ]
        l2 = [{
            "session_key": session_key,
            "session_inclusion_probability": 0.5,
            "episodes": [
                {"u_start": index, "u_end": index, "stage": "S2", "events": events if index == 1 else events[:1]}
                for index in range(1, 4)
            ],
        }]
        weights = (7 / 3, 13 / 7, 19 / 5)
        l3 = [{
            "session_key": session_key,
            "episodes": [
                {"ep_uid": str(index), "inclusion_weight": weight,
                 "checks": [{"check_id": "D4-C1", "verdict": verdict}]}
                for index, (verdict, weight) in enumerate(zip(("STRONG", "BASIC", "FAIL"), weights), start=1)
            ],
        }]
        l3[0]["episodes"][1]["excluded_model_only"] = [{"check_id": "D5-C1"}]
        report = aggregate_scores(
            l2, l3, l3_model="synthetic@example.test",
            sampling_meta={"filtered_run": True},
        )
        payload = build_research_submission(
            report, l2, l3, host_harness="synthetic-private-host",
            raw_telemetry={"M1": {"active_span": ["2026-04-02", "2026-04-05"]}},
        )
        summary = payload["capability_profile"]
        self.assertEqual(summary["checks"]["D4-C1"], {
            "strong": 1, "basic": 1, "fail": 1, "excluded_model_only": 0, "not_triggered_count": 0,
            "weighted_strong": 7 / 3, "weighted_basic": 13 / 7, "weighted_fail": 19 / 5,
            "weight_sq_sum": sum(weight * weight for weight in weights),
        })
        self.assertEqual(summary["event_type_counts"]["decision_fork"], 4)
        self.assertEqual(summary["event_arc_counts"]["decision_fork"], 3)
        self.assertEqual(summary["weighted_event_type_counts"]["decision_fork"], 8)
        self.assertEqual(summary["weighted_event_arc_counts"]["decision_fork"], 6)
        self.assertEqual(summary["weighted_episode_stage_counts"]["S2"], 6)
        self.assertEqual(summary["weighted_actor_attribution_counts"]["global"]["human_authored"], sum(weights))
        self.assertEqual(summary["weighted_actor_attribution_counts"]["by_dimension"]["D5"]["model_only_uncredited"], weights[1])
        self.assertEqual(summary["composite"]["graduation_status"], "provisional_partial_coverage")
        self.assertGreater(summary["composite"]["final_score_pct"], 0)
        self.assertTrue(summary["coverage"]["sampling"]["filtered_run"])
        self.assertEqual(payload["submission_meta"]["observation_window"]["observed_span_days"], 4)
        for forbidden in ("synthetic-", "2026-04-02", "2026-04-05", '"slices"'):
            self.assertNotIn(forbidden, json.dumps(payload))
        self.assertIn("N=3", render_submission_preview(payload))
        self.assertEqual(audit_submission_privacy(payload), [])

        del report["checks"]["D4-C1"]["weight_sq_sum"]
        with self.assertRaisesRegex(ValueError, "checks.D4-C1"):
            build_research_submission(report, l2, l3, raw_telemetry={"M1": {}})

    def test_known_unweighted_counts_and_calibration_token_exports(self):
        sessions = [{"episodes": [{"stage": "S1", "u_start": 1, "u_end": 1, "events": []}]}]
        report = aggregate_scores(sessions, [], l2_model="anthropic/sonnet:effort=medium", routing_meta={
            "l3_model": "openai/gpt-7-fictional", "l3_candidate": {"effort": "max"},
            "l2_canary": {"canary_suite_id": "synthetic-v1", "canary_sha256": "ab" * 32},
        })
        raw = {"M1": {
            "session_counts": {"by_client": {
                "codex": {"all_human_sessions_count": 3, "human_turns": 8},
                "fictional-a": {"all_human_sessions_count": 1, "human_turns": 2},
                "fictional-b": {"all_human_sessions_count": 1},
            }},
            "token_usage": {
                "total": {"total_tokens": 100},
                "coverage": {"sessions_total": 5, "sessions_with_observed_usage": 2, "observed_turns": 3},
                "by_model": [
                    {"model_id": "anthropic/sonnet", "native_tokens": 40},
                    {"label": "未能归属到具体模型", "native_tokens": 35},
                    {"label": "synthetic@example.test", "native_tokens": 25},
                ],
            },
        }}
        result = build_research_submission(report, sessions, [], raw_telemetry=raw)
        judges = result["judge_calibration"]
        self.assertEqual((judges["l2_model"], judges["l2_reasoning_effort"]), ("sonnet", "medium"))
        self.assertEqual((judges["l3_model"], judges["l3_reasoning_effort"]), ("gpt-7-fictional", "max"))
        self.assertEqual((judges["canary_suite_id"], judges["canary_sha256"]), ("synthetic-v1", "ab" * 8))
        m1 = result["telemetry_m_summary"]["M1"]
        self.assertEqual(m1["clients_present"], ["codex", "other"])
        self.assertEqual(m1["by_client"], {"codex": {"sessions": 3, "human_turns": 8},
                                           "other": {"sessions": 2, "human_turns": None}})
        self.assertEqual(m1["token_usage"]["coverage"]["observed_turns"], 3)
        self.assertIsNone(m1["token_usage"]["coverage"]["total_turns"])
        self.assertEqual([x["model"] for x in m1["token_usage"]["top_models"]], ["sonnet", "unattributed", "other"])
        profile = result["capability_profile"]
        for counts in ("actor_attribution_counts", "episode_stage_counts", "event_type_counts", "event_arc_counts"):
            self.assertEqual(profile[counts], profile[f"weighted_{counts}"])
        self.assertFalse(profile["coverage"]["sampling"]["filtered_run"])

    def test_sampling_design_version_is_exported_only_when_recorded(self):
        field = "sampling_design_version"
        cases = (
            ({field: 1}, 1),
            ({field: 2}, 2),
            ({field: 2.0}, 2.0),
            ({field: 3}, 3),
            ({field: None}, None),
            ({}, None),
            (None, None),
        )
        for sampling_meta, version in cases:
            with self.subTest(sampling_meta=sampling_meta):
                report = aggregate_scores([], [], sampling_meta=sampling_meta)
                payload = build_research_submission(report, [], [], raw_telemetry={"M1": {}})
                versions = payload["submission_meta"]["bench_versions"]
                if version is None:
                    self.assertNotIn(field, versions)
                else:
                    self.assertEqual(versions[field], version)
                sampling = payload["capability_profile"]["coverage"]["sampling"]
                self.assertNotIn(field, sampling)
                self.assertNotIn("unit", sampling["episodes"])
                self.assertNotIn("limit", sampling["episodes"])
        for version in (True, 6):
            with self.subTest(invalid_version=version):
                invalid = aggregate_scores([], [], sampling_meta={field: version})
                with self.assertRaisesRegex(ValueError, "sampling_design_version"):
                    build_research_submission(invalid, [], [], raw_telemetry={"M1": {}})

    def test_v4_and_v5_export_the_l3_unit_and_only_the_applicable_cap(self):
        for metadata, limit in (
            ({"unit": "decision_point", "max_decisions": 520, "max_episodes": None}, {"limit": 520}),
            ({"unit": "work_arc", "max_decisions": None, "max_episodes": 120}, {"limit": 120}),
            ({"unit": "work_arc", "limit": None}, {"limit": None}),
            ({"unit": "decision_point", "max_episodes": None}, {}),
        ):
            for version in (4, 5):
                with self.subTest(metadata=metadata, version=version):
                    report = aggregate_scores([], [], sampling_meta={"sampling_design_version": version, "episodes": {
                        **metadata, "decision_ids": ["offline-private-decision"],
                    }})
                    payload = build_research_submission(report, [], [], raw_telemetry={"M1": {}})
                    self.assertEqual(payload["submission_meta"]["bench_versions"]["sampling_design_version"], version)
                    self.assertEqual(payload["capability_profile"]["coverage"]["sampling"]["episodes"], {
                        "unit": metadata["unit"], **limit,
                        "total_episodes": None, "eligible_episodes": None,
                        "selected_episodes": None, "completed_episodes": None,
                    })

    def test_missing_and_known_zero_telemetry_stay_distinct(self):
        report = aggregate_scores([], [])
        raw = {
            "M1": {"token_usage": {"total": {"total_tokens": None, "priced_tokens": 0, "unpriced_tokens": 0}}},
            "M2": {"native_runs": {
                "total": {"exact": {"runs": 2, "human_inputs": 2, "observed_steps": 7}},
                "coverage": {"overall": {"human_inputs": 3}},
            }},
            "M3": {
                "sessions_with_observed_writes": 0, "file_write_operations": 0,
                "material_session_counts": {"backend_code": 0},
                "file_ops_domain_distribution": {"docs_content": {"count": 0, "ratio": None}},
            },
            "M4": {"sortable_sessions_count": 3, "observed_execution_seconds": 120, "parallel_seconds": 0},
            "M5": {
                "skill_and_script_reuse": {"unknown_sessions": 2},
                "cross_session_handoff_ratio": {"unknown_sessions": 1},
            },
        }
        payload = build_research_submission(report, [], [], raw_telemetry=raw)["telemetry_m_summary"]
        self.assertIsNone(payload["M1"]["token_usage"]["total_tokens"])
        self.assertIsNone(payload["M1"]["token_usage"]["priced_tokens"])
        self.assertEqual(payload["M2"]["complete_run_steps"], 7)
        self.assertEqual(payload["M2"]["total_inputs"], 3)
        self.assertEqual(payload["M3"]["locatable_write_operations"], 0)
        self.assertIsNone(payload["M3"]["material_session_counts"]["backend_code"])
        self.assertIsNone(payload["M3"]["file_ops_domain_counts"]["docs_content"])
        self.assertEqual(payload["M4"]["observed_parallel_seconds"], 0)
        self.assertEqual(payload["M5"]["method_invocation_unknown_sessions"], 2)
        self.assertEqual(payload["M5"]["explicit_handoff_unknown_sessions"], 1)
        raw["M1"].update(
            session_counts={"all_human_sessions_count": 3},
            tool_use={"sessions_with_calls": 0, "sessions_without_calls": 3, "sessions_unknown": 0},
        )
        known_no_tools = build_research_submission(report, [], [], raw_telemetry=raw)["telemetry_m_summary"]["M3"]
        self.assertEqual(known_no_tools["material_session_counts"]["backend_code"], 0)
        self.assertEqual(known_no_tools["file_ops_domain_counts"]["docs_content"], 0)

        raw["M1"]["token_usage"]["total"]["total_tokens"] = 0
        raw["M1"]["tool_use"].update(sessions_with_calls=1, sessions_without_calls=2)
        zero_writes = build_research_submission(report, [], [], raw_telemetry=raw)["telemetry_m_summary"]["M3"]
        self.assertEqual(zero_writes["file_ops_domain_counts"]["docs_content"], 0)
        raw["M3"]["successful_write_steps_without_path"] = 1
        unknown_writes = build_research_submission(report, [], [], raw_telemetry=raw)["telemetry_m_summary"]["M3"]
        self.assertIsNone(unknown_writes["file_ops_domain_counts"]["docs_content"])
        raw["M3"].update(sessions_with_observed_writes=1, file_write_operations=1)
        raw["M3"]["material_session_counts"]["data_tables"] = 1
        raw["M3"]["file_ops_domain_distribution"]["data_tables"] = {"count": 1}
        observed = build_research_submission(report, [], [], raw_telemetry=raw)["telemetry_m_summary"]
        self.assertEqual(observed["M1"]["token_usage"]["total_tokens"], 0)
        self.assertEqual(observed["M1"]["token_usage"]["priced_tokens"], 0)
        self.assertEqual(observed["M3"]["material_session_counts"]["backend_code"], 0)
        self.assertEqual(observed["M3"]["file_ops_domain_counts"]["docs_content"], 0)

    def test_concurrent_rebuild_preserves_private_bytes_and_submission_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = self._write_synthetic_evaluation(root, {"M1": {}})
            with self.assertRaisesRegex(ValueError, "--snapshot"):
                build_and_save_submission(root, install_id_enabled=False)
            options = {"snapshot_dir": snap, "install_id_enabled": False}
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(build_and_save_submission, root, **options)
                second = pool.submit(build_and_save_submission, root, **options)
                original, target = first.result()
                self.assertEqual(second.result(), (original, target))
            original_id = original["submission_meta"]["submission_id"]
            self.assertEqual(uuid.UUID(original_id).version, 4)
            original_bytes = target.read_bytes()
            if os.name == "posix":
                self.assertEqual(target.stat().st_mode & 0o777, 0o600)
            self.assertEqual(build_and_save_submission(root, **options), (original, target))
            self.assertEqual(target.read_bytes(), original_bytes)
            modified, _ = build_and_save_submission(root, execution_mode="local_cli", **options)
            self.assertNotEqual(modified["submission_meta"]["submission_id"], original_id)

    def test_missing_m1_stops_before_installation_id_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = self._write_synthetic_evaluation(root, {"M1": []})
            with patch("semantic.submission._get_install_dedup_hash") as get_install_hash:
                with self.assertRaisesRegex(ValueError, "require M1 telemetry"):
                    build_and_save_submission(root, snapshot_dir=snap)
                get_install_hash.assert_not_called()
            self.assertFalse((root / "anonymous_submission.json").exists())

    def test_installation_hash_is_validated_and_privacy_audited_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = self._write_synthetic_evaluation(root, {"M1": {}})
            with patch("semantic.submission._get_install_dedup_hash", return_value="invalid"):
                with self.assertRaisesRegex(ValueError, r"submission_meta\.install_dedup_hash"):
                    build_and_save_submission(root, snapshot_dir=snap)
            self.assertFalse((root / "anonymous_submission.json").exists())

            install_hash = hashlib.sha256(b"synthetic installation").hexdigest()
            audited_hashes = []

            def record_audit(payload):
                audited_hashes.append(payload["submission_meta"]["install_dedup_hash"])
                return audit_submission_privacy(payload)

            with (
                patch("semantic.submission._get_install_dedup_hash", return_value=install_hash),
                patch("semantic.submission.audit_submission_privacy", side_effect=record_audit),
            ):
                payload, target = build_and_save_submission(root, snapshot_dir=snap)
            self.assertEqual(audited_hashes, [install_hash])
            self.assertEqual(payload["submission_meta"]["install_dedup_hash"], install_hash)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), payload)

    def test_installation_id_is_local_random_private_and_resettable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "anon_install_id"
            self.assertIsNone(_get_install_dedup_hash(enabled=False, cache_path=path))
            self.assertFalse(path.exists())
            with ThreadPoolExecutor(max_workers=4) as pool:
                hashes = list(pool.map(lambda _: _get_install_dedup_hash(cache_path=path), range(4)))
            original = hashes[0]
            self.assertEqual(hashes, [original] * 4)
            raw_id = path.read_text().strip()
            self.assertEqual(uuid.UUID(raw_id).version, 4)
            self.assertEqual(original, hashlib.sha256(f"else-human-bench:install:v1:{raw_id}".encode()).hexdigest())
            if os.name == "posix":
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            payload = build_research_submission(aggregate_scores([], []), [], [], raw_telemetry={"M1": {}},
                                                install_dedup_hash=original)
            self.assertEqual(audit_submission_privacy(payload), [])
            self.assertNotIn(raw_id, json.dumps(payload))
            path.unlink()
            self.assertNotEqual(_get_install_dedup_hash(cache_path=path), original)
