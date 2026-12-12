"""Exercise the regular CLI with fixed synthetic judges. No host account or personal input."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run_semantic_eval
from scripts.validate_semantic import select_stratified_holdout
from semantic.cache import SemanticCache
from semantic.context_builder import build_session_view
from semantic.l2_segmenter import segment_session
from semantic.llm_client import LLMBackend, LLMCallResult
from semantic.subagent_bridge import export_l2_shards, import_l2_and_export_l3
from tests.semantic_fixtures import scripted_checks


class FixedTwoPassJudge(LLMBackend):
    backend_name = "offline-fixture"

    def __init__(self, fail_episode=None, *, merge_arc=False, fail_cutoff=None):
        self.requests = []
        self.lock = threading.Lock()
        self.fail_episode = fail_episode
        self.merge_arc = merge_arc
        self.fail_cutoff = fail_cutoff

    @property
    def model_id(self):
        return "offline-fixture"

    def _episodes(self, prompt):
        indices = json.loads(re.search(r"window_turn_indices=(\[[\d, ]+\])", prompt)[1])
        events = [{"event_type": "decision_fork", "turn_indices": [i], "target": f"choice-{i}",
                   "evidence_note": "A decision was made."} for i in indices]
        common = {"stage": "S1", "is_sim": False, "goal_summary": "Choose."}
        if self.merge_arc:
            return [{**common, "u_start": indices[0], "u_end": indices[-1], "events": events}]
        return [{**common, "u_start": i, "u_end": i, "events": [event]} for i, event in zip(indices, events)]

    def _call_once(self, *, system_prompt, user_prompt, schema, schema_name):
        with self.lock:
            self.requests.append(schema_name)
        if schema_name == "l2_segmentation":
            reply = {"episodes": self._episodes(user_prompt)}
        elif schema_name == "l2_batch_segmentation":
            blocks = re.findall(r'=== \[SESSION session_key="([^"]+)"\] ===\n(.*?)\n=== \[/SESSION\] ===',
                                user_prompt, re.S)
            reply = {"sessions": [{"session_key": key, "episodes": self._episodes(prompt)} for key, prompt in blocks]}
        else:
            if self.fail_episode is not None and f"ep_uid={self.fail_episode}," in user_prompt:
                raise RuntimeError("Synthetic unavailable episode")
            if self.merge_arc:
                cutoff = int(re.search(r"turns=\d+\.\.(\d+)", user_prompt)[1])
                if cutoff == self.fail_cutoff:
                    raise RuntimeError("Synthetic unavailable decision")
                if cutoff == 1 and "I choose option 1." in user_prompt:
                    raise AssertionError("L3 evidence includes a future turn")
            reply = scripted_checks(user_prompt)
        return LLMCallResult(data=reply, backend=self.backend_name, model=self.model_id, latency_ms=1)


class TwoStageCLIContract(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.snapshot = self.root / "snapshot"
        self.snapshot.mkdir()
        records = []
        for number, length in enumerate([42, 2, 2, 2]):
            key = f"fixture-{number}"
            turns = [{"event_id": f"{key}-{i}", "timestamp": f"2026-04-07T09:{i:02}:00Z",
                      "user_text": f"I choose option {i}.", "steps": []} for i in range(length)]
            records.append({"client": "fixture", "session_id": key, "started_at": turns[0]["timestamp"],
                            "human_turn_count": length, "turns": turns,
                            "context_path": [{"event_id": t["event_id"]} for t in turns]})
        (self.snapshot / "canonical_sessions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))

    def evaluate(self, directory, workers, *extra, fail_episode=None, merge_arc=False, fail_cutoff=None):
        backend = FixedTwoPassJudge(fail_episode, merge_arc=merge_arc, fail_cutoff=fail_cutoff)
        decision = SimpleNamespace(
            host_harness="fixture", detection_reason="offline", calibration_status="test",
            l2_backend=backend, l3_backend=backend,
            to_dict=lambda: {"l2_model": backend.model_id, "l3_model": backend.model_id},
        )
        out = self.root / directory
        args = ["--snapshot", str(self.snapshot), "--output", str(out), "--workers", str(workers),
                "--no-submission", "--max-retries", "1", *extra]
        # A snapshot-wide owner index must be shared by all per-session views.
        with patch.object(run_semantic_eval, "resolve_routed_backends", return_value=decision), \
             patch("semantic.context_builder.index_session_turns", side_effect=AssertionError("Repeated owner scan")), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_semantic_eval.main(args), 0)
        report = json.loads((out / "score_report.json").read_text())
        l3 = [json.loads(line) for line in (out / "l3_judgements.jsonl").read_text().splitlines()]
        selected = {ep["ep_uid"] for rec in l3 for ep in rec["episodes"]}
        return backend.requests, report, selected

    def test_phase_barrier_sampling_cache_and_workers(self):
        selection = None
        for workers in (1, 4):
            name = f"sample-{workers}"
            requests, score, picked = self.evaluate(name, workers, "--max-episodes", "5", "--no-batch")
            self.assertEqual(len(picked), 5)
            perf = score["performance"]
            self.assertEqual(perf["l2_work_units"], 4)
            self.assertEqual(perf["l2_llm_calls"], 5)  # one 42-turn session uses two windows
            self.assertEqual(perf["l3_llm_calls"], 5)
            self.assertEqual(requests, ["l2_segmentation"] * 5 + ["l3_judgement"] * 5)
            self.assertEqual(score["sampling"]["episodes"]["unit"], "work_arc")
            self.assertEqual(score["sampling"]["episodes"]["limit"], 5)
            if selection is not None:
                self.assertEqual(selection, picked)
            selection = picked
            repeated, cached, cached_selection = self.evaluate(name, workers, "--max-episodes", "5", "--no-batch")
            self.assertEqual(repeated, [])
            self.assertEqual(cached["performance"]["l2_llm_calls"], 0)
            self.assertEqual(cached["performance"]["l3_llm_calls"], 0)
            self.assertEqual(cached_selection, selection)
            self.assertEqual(cached["composite"], score["composite"])

    def test_full_overrides_both_limits(self):
        _, small, few = self.evaluate("limited", 1, "--max-sessions", "2", "--max-episodes", "1")
        self.assertEqual(small["performance"]["l2_work_units"], 2)
        self.assertEqual(len(few), 1)
        self.assertFalse(small["sampling"]["filtered_run"])
        self.assertEqual(small["sampling"]["sampling_design_version"], 5)
        _, full, all_arcs = self.evaluate("full", 4, "--max-sessions", "2", "--max-episodes", "1", "--full")
        self.assertEqual(full["performance"]["l2_work_units"], 4)
        self.assertEqual(len(all_arcs), 48)
        self.assertEqual(full["performance"]["l3_llm_calls"], 48)
        self.assertEqual(full["sampling"]["episodes"]["unit"], "work_arc")
        self.assertIsNone(full["sampling"]["episodes"]["limit"])
        _, full_from_decisions, same_arcs = self.evaluate("full-with-point-cap", 4, "--max-decisions", "1", "--full")
        self.assertEqual(same_arcs, all_arcs)
        self.assertEqual(full_from_decisions["sampling"]["episodes"]["unit"], "work_arc")
        self.assertIsNone(full_from_decisions["sampling"]["episodes"]["limit"])

    def test_cli_and_gui_freeze_identical_spread_samples_and_joint_weights(self):
        name = "spread"
        _, report, chosen = self.evaluate(name, 3, "--max-sessions", "3", "--max-decisions", "13", "--seed", "41")
        cli = [json.loads(line) for line in (self.root / name / "l3_judgements.jsonl").read_text().splitlines()]
        weights = {ep["ep_uid"]: ep["inclusion_weight"] for session in cli for ep in session["episodes"]}
        self.assertEqual(len(weights), 13)
        gui = self.root / "gui-spread"
        judge = FixedTwoPassJudge()
        l2 = export_l2_shards(self.snapshot, gui, judge_model=judge.model_id, max_sessions=3,
                              max_decisions=13, sample_seed=41)
        for shard in l2["shards"]:
            items = json.loads(Path(shard["input_path"]).read_text())["items"]
            results = {item["item_id"]: {"episodes": judge._episodes(item["prompt"])} for item in items}
            Path(shard["output_path"]).write_text(json.dumps({"binding": shard["binding"], "results": results}))
        manifest = import_l2_and_export_l3(self.snapshot, gui, judge_model=judge.model_id)
        self.assertEqual(manifest["sampling_meta"]["sampling_design_version"], 5)
        self.assertEqual(manifest["episode_weights"], weights)
        self.assertEqual(set(manifest["ep_meta"]), chosen)
        self.assertEqual(manifest["sampling_meta"]["episodes"]["strata"], report["sampling"]["episodes"]["strata"])

    def test_default_decision_mode_batches_only_short_l2_sessions(self):
        requests, report, judged = self.evaluate("default", 3)
        self.assertEqual(set(requests[:3]), {"l2_segmentation", "l2_batch_segmentation"})
        self.assertEqual(requests.count("l2_segmentation"), 2)  # two windows of the long session
        self.assertEqual(requests.count("l2_batch_segmentation"), 1)  # three separate short sessions
        self.assertEqual(requests[3:], ["l3_judgement"] * 48)
        self.assertEqual(len(judged), 48)
        self.assertTrue(all("/decision/" in uid for uid in judged))
        design = report["sampling"]["episodes"]
        self.assertEqual((design["unit"], design["limit"]), ("decision_point", 555))

    def test_partial_decision_failure_keeps_successful_sibling_and_resumes(self):
        args = ("--max-decisions", "2", "--session-id", "fixture-1", "--continue-on-error")
        _, report, judged = self.evaluate("partial-decision", 2, *args, merge_arc=True, fail_cutoff=2)
        arc = "fixture:fixture-1:1"
        self.assertEqual(judged, {f"{arc}/decision/1"})
        self.assertEqual(report["execution_status"], "partial")
        failed, = report["failed_episodes"]
        self.assertEqual((failed["ep_uid"], failed["source_ep_uid"], failed["decision_cutoff"]),
                         (f"{arc}/decision/2", arc, 2))
        coverage = report["coverage"]["execution"]
        self.assertEqual([coverage[f"l3_{key}_episodes"] for key in ("selected", "completed", "failed")], [2, 1, 1])
        self.assertTrue(report["coverage"]["execution_degraded"])
        requests, resumed, both = self.evaluate("partial-decision", 2, *args, merge_arc=True)
        self.assertEqual(both, {f"{arc}/decision/1", f"{arc}/decision/2"})
        self.assertEqual(requests, ["l3_judgement"])
        self.assertEqual(resumed["execution_status"], "completed")

    def test_decision_mode_records_weight_and_retains_canonical_candidate_id(self):
        _, report, chosen = self.evaluate("one-point", 2, "--max-decisions", "1", "--session-id", "fixture-1",
                                          merge_arc=True)
        output = self.root / "one-point"
        source = json.loads((output / "l2_episodes.jsonl").read_text())["episodes"][0]
        result, = json.loads((output / "l3_judgements.jsonl").read_text())["episodes"]
        candidate, = [q for q in source["candidate_checks"] if max(q["event_turn_indices"]) == result["decision_cutoff"]]
        self.assertEqual(chosen, {result["ep_uid"]})
        self.assertEqual(result["source_ep_uid"], source["ep_uid"])
        self.assertEqual(result["checks"][0]["candidate_id"], candidate["candidate_id"])
        self.assertEqual(result["inclusion_weight"], 2)
        self.assertEqual(result["conditional_inclusion_probability"], 0.5)
        self.assertEqual(report["execution_status"], "completed")
        self.assertEqual(report["coverage"]["execution"]["l3_failed_episodes"], 0)

    def test_continue_on_error_retains_other_arc_and_reports_execution_gap(self):
        _, report, judged = self.evaluate("partial", 2, "--full", "--session-id", "fixture-1",
                                          "--continue-on-error", fail_episode="fixture:fixture-1:2")
        l2 = json.loads((self.root / "partial" / "l2_episodes.jsonl").read_text())
        self.assertEqual(len(l2["episodes"]), 2)
        self.assertEqual(judged, {"fixture:fixture-1:1"})
        self.assertEqual(report["execution_status"], "partial")
        self.assertEqual([ep["ep_uid"] for ep in report["failed_episodes"]], ["fixture:fixture-1:2"])
        coverage = report["coverage"]["execution"]
        self.assertEqual(coverage["l3_selected_episodes"], 2)
        self.assertEqual(coverage["l3_completed_episodes"], 1)
        self.assertEqual(coverage["l3_failed_episodes"], 1)
        self.assertEqual(coverage["l3_execution_gap_ratio"], 0.5)
        self.assertEqual(coverage["l2_failure_ratio"], 0.0)
        self.assertGreater(coverage["gap_ratio"], 0)
        self.assertTrue(report["coverage"]["execution_degraded"])
        self.assertEqual(report["composite"]["graduation_status"], "execution_degraded_unscored")
        self.assertIsNone(report["composite"]["final_score_pct"])
        self.assertTrue(report["sampling"]["filtered_run"])

    def test_limit_zero_and_client_selection_are_recorded_as_filtered_runs(self):
        for key, args in (("limit-zero", ("--limit", "0")), ("client", ("--client", "fixture"))):
            with self.subTest(key=key):
                _, report, _ = self.evaluate(key, 1, "--max-episodes", "1", *args)
                self.assertTrue(report["sampling"]["filtered_run"])

    def test_corrupt_l2_hits_are_recomputed_on_normal_cli(self):
        args = ("--full", "--session-id", "fixture-1")
        directory = "corrupt"
        self.evaluate(directory, 1, *args)
        cache = self.root / directory / "semantic_cache.sqlite"
        with contextlib.closing(sqlite3.connect(cache)) as db, db:
            raw, meta = db.execute("SELECT payload_json,meta_json FROM entries WHERE stage_kind='l2'").fetchone()
            result, metadata = json.loads(raw), json.loads(meta)
            result["episodes"][0]["candidate_checks"][0]["candidate_id"] = "wrong"
            # Even when stored consistently with its digest, derived candidate
            # identities must be checked against the actual episode and evidence.
            metadata["payload_sha256"] = hashlib.sha256(
                json.dumps(result, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
            db.execute("UPDATE entries SET payload_json=?,meta_json=? WHERE stage_kind='l2'",
                       (json.dumps(result), json.dumps(metadata)))
        self.assertEqual(self.evaluate(directory, 1, *args)[0], ["l2_segmentation"])
        with contextlib.closing(sqlite3.connect(cache)) as db, db:
            db.execute("UPDATE entries SET payload_json='{' WHERE stage_kind='l2'")
        self.assertEqual(self.evaluate(directory, 1, *args)[0], ["l2_segmentation"])
        self.assertEqual(self.evaluate(directory, 1, *args)[0], [])

    def test_untracked_view_content_and_holdout_source_bindings(self):
        sessions = [json.loads(line) for line in (self.snapshot / "canonical_sessions.jsonl").read_text().splitlines()]
        short = sessions[-1]
        backend = FixedTwoPassJudge()
        with SemanticCache(self.root / "direct.sqlite") as cache:
            for text in ("First constraint.", "Changed constraint.", "Changed constraint."):
                short["turns"][0]["user_text"] = text
                segment_session(build_session_view(sessions, short), backend, cache=cache)
        self.assertEqual(backend.requests, ["l2_segmentation", "l2_segmentation"])

        long = sessions[0]
        long["client"] = "codex"
        path = self.snapshot / "canonical_sessions.jsonl"
        path.write_text(json.dumps(long) + "\n")
        _, first = select_stratified_holdout(self.snapshot, None)
        long["turns"][0]["user_text"] = "Updated human decision."
        path.write_text(json.dumps(long) + "\n")
        _, second = select_stratified_holdout(self.snapshot, None)
        self.assertEqual(first[0]["session_id"], second[0]["session_id"])
        self.assertNotEqual(first[0]["source_snapshot_sha256"], second[0]["source_snapshot_sha256"])
