"""Causal decision cutoffs, inherited evidence and lossless human instructions."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from parsers.common import finish_step, make_step
from semantic.context_builder import _summarize_steps, build_session_view, load_snapshot_sessions, render_decision_history
from semantic.l2_segmenter import _attach_episode_metadata, _render_window_prompt, stitch_window_episodes, valid_l2_episodes
from semantic.l3_judge import _decision_inputs, _render_episode_prompt, build_candidate_checks, group_candidates_by_decision
from semantic.schemas import validate_l2_window


def ts(minute):
    return f"2026-01-10T13:{minute:02d}:00+00:00"


def turn(key, minute, text, **fields):
    return {"event_id": key, "timestamp": ts(minute), "user_text": text, "steps": [], **fields}


def session(turns, key="synthetic", **fields):
    return {"client": "sample", "session_id": key, "turns": turns, **fields}


def episode(first, last, **fields):
    return {"ep_uid": "synthetic:arc", "u_start": first, "u_end": last, "stage": "S4", **fields}


class CausalEvidenceTests(unittest.TestCase):
    def test_upstream_request_cannot_reassign_its_cutoff_to_a_different_arc(self):
        src = session([turn("prior", 1, "Discuss options."), turn("upstream", 2, "Forwarded plan.",
                       possible_text_sources=[{"kind": "upstream_agent_proposal"}]),
                       turn("instruction", 3, "Preserve the current URL.")])
        view = build_session_view([src], src)
        raw = [{"u_start": 1, "u_end": 1, "stage": "S1", "events": []},
               {"u_start": 2, "u_end": 3, "stage": "S2", "events": [
                    {"event_type": "framing_request", "target": "plan", "turn_indices": [1, 2]},
                    {"event_type": "constrained_change", "target": "URL", "turn_indices": [2, 3]},
               ]}]
        arcs = _attach_episode_metadata(view, raw)
        self.assertTrue(valid_l2_episodes(view, arcs))
        self.assertEqual([ev["turn_indices"] for ev in arcs[1]["events"]], [[3]])
        rebuilt = build_candidate_checks(view, {**arcs[1], "events": raw[1]["events"]})
        self.assertEqual(rebuilt, arcs[1]["candidate_checks"])
        self.assertEqual([q["check_id"] for q in rebuilt], ["D1-C3"])

    def test_cross_arc_references_survive_window_seam_only_for_their_own_decision(self):
        source = session([turn(str(i), i, f"Evidence-{i}") for i in range(1, 13)])
        view = build_session_view([source], source)
        windows = [
            (list(range(1, 9)), [episode(1, 8, stage="S1", events=[])]),
            (list(range(3, 13)), [episode(3, 7, stage="S1", events=[]), episode(8, 12, events=[
                {"event_type": "decision_fork", "target": "draft", "turn_indices": [3, 8]},
                {"event_type": "delivery_or_release_gate", "target": "draft", "turn_indices": [4, 11]},
            ])]),
        ]
        arcs = _attach_episode_metadata(view, stitch_window_episodes(windows))
        self.assertTrue(valid_l2_episodes(view, arcs))
        current = arcs[-1]
        first, last = _decision_inputs(view, current, current["candidate_checks"])
        for item, expected, unrelated in ((first, 3, 4), (last, 4, 3)):
            cutoff, routing, prompt, visible = item
            self.assertEqual(routing[0]["event_turn_indices"], [expected, cutoff])
            self.assertIn(expected, visible)
            self.assertIn(f"Evidence-{expected}", prompt)
            self.assertNotIn(f"Evidence-{unrelated}", prompt)
            self.assertNotIn("Evidence-12", prompt)
        self.assertNotIn("Evidence-11", first[2])

    def test_referenced_sibling_is_never_exposed_or_advertised_as_evidence(self):
        source = session([turn("a", 1, "Shared", user_message_id="a"),
                          turn("b", 2, "Sibling", parent_message_id="a"),
                          turn("c", 3, "Decision", parent_message_id="a")])
        view = build_session_view([source], source)
        arc = episode(3, 3)
        _, routing, prompt, visible = next(_decision_inputs(view, arc, [{"event_turn_indices": [1, 2, 3]}]))
        self.assertEqual(visible, {1, 3})
        self.assertEqual(routing[0]["event_turn_indices"], [1, 3])
        self.assertNotIn("Sibling", prompt)

    def test_l2_rejects_boolean_turns_and_non_opening_handoffs(self):
        event = {"event_type": "cross_session_handoff", "turn_indices": [1], "target": "first"}
        arc = episode(1, 3, is_sim=False, events=[event])
        self.assertEqual(validate_l2_window({"episodes": [arc]}, [1, 2, 3]), [])
        for change in ({"u_start": True}, {"events": [{**event, "turn_indices": [True]}]},
                       {"events": [{**event, "turn_indices": [1, 3]}]}):
            self.assertTrue(validate_l2_window({"episodes": [{**arc, **change}]}, [1, 2, 3]))

    def test_failed_and_unknown_commands_identify_targets_without_reporting_writes(self):
        steps = [{"tool_name": "edit_file", "timestamp": ts(1), "ended_at": ts(2), "outcome": outcome,
                  "write_paths": [f"{outcome}.md"]} for outcome in ("success", "unknown", "error")]
        source = session([turn("first", 0, "Edit", steps=steps), turn("next", 3, "Review")])
        view = build_session_view([source], source)
        for prompt in (_render_window_prompt(view, view.turns), _render_episode_prompt(view, episode(1, 2), [])[0]):
            self.assertIn('"writes": 1', prompt)
            self.assertIn("WRITES: success.md", prompt)
            for outcome in ("unknown", "error"):
                self.assertIn(f"WRITE_TARGETS_UNCONFIRMED: {outcome}.md", prompt)
                self.assertNotIn(f"WRITES: {outcome}.md", prompt)

    def test_exact_source_receipt_is_not_repeated_in_later_branch_evidence(self):
        step = {"tool_name": "exec_command", "command": "pytest fixture_initial", "outcome": "success",
                "timestamp": ts(0), "ended_at": ts(1), "result_visible_at": ts(1)}
        src = session([turn("first", 2, "Continue", steps=[step]), turn("decision", 3, "Release")])
        view = build_session_view([src], src)
        prompt = "\n".join(render_decision_history([("TURN", t) for t in view.turns], cutoff=view.turns[-1]))
        self.assertEqual(prompt.count("pytest fixture_initial"), 1)
        self.assertIn("receipt_visibility=ui_confirmed", prompt)

    def test_each_decision_sees_only_tool_receipts_and_human_statements_available_then(self):
        step = make_step("exec_command", {"cmd": "pytest tests/test_counts.py"}, ts(1), "/tmp", "check")
        step.update(outcome="success", ended_at=ts(6), result_visible_at=ts(6))
        source = session([turn("start", 0, "Check the counts.", steps=[step]),
                          turn("gate", 2, "Release."), turn("followup", 8, "LATER_DISCLOSURE")])
        view = build_session_view([source], source)
        arc = episode(1, 3, goal_summary="a future outcome")
        events = [{"event_turn_indices": [2], "evidence_note": "a future outcome"},
                  {"event_turn_indices": [3]}]
        groups = group_candidates_by_decision(arc, events)
        self.assertEqual([cutoff for cutoff, _ in groups], [2, 3])
        with self.assertRaises(ValueError):
            _render_episode_prompt(view, arc, events)
        l2 = _render_window_prompt(view, view.turns[:2])
        early, allowable = _render_episode_prompt(view, arc, groups[0][1])
        for prompt in (l2, early):
            self.assertNotIn("TEST[ok]", prompt)
            self.assertNotIn("LATER_DISCLOSURE", prompt)
            self.assertIn("pending_at_turn_time", prompt)
        self.assertNotIn("a future outcome", early)
        self.assertEqual(allowable, {1, 2})
        late, _ = _render_episode_prompt(view, arc, groups[1][1])
        self.assertIn("TEST[ok]", late)

    def test_unknown_receipt_times_and_late_ui_are_redacted(self):
        for times in ({}, {"ended_at": ts(1), "result_visible_at": ts(7)}):
            command = {"tool_name": "exec_command", "command": "pytest", "outcome": "success",
                       "timestamp": ts(1), "result": "private future result", **times}
            source = session([turn("a", 0, "check", steps=[command]), turn("b", 3, "publish")])
            view = build_session_view([source], source)
            prompt, _ = _render_episode_prompt(view, episode(1, 2), [])
            self.assertNotIn("TEST[ok]", prompt)
            self.assertIn("pending_at_turn_time", prompt)
            self.assertNotIn("private future result", prompt)

        earlier = turn("a", 0, "test", steps=[{"tool_name": "exec_command", "command": "pytest",
                       "ended_at": ts(1), "timestamp": ts(0), "outcome": "success", "result_visible_at": ts(1)}])
        undated = {"event_id": "b", "user_text": "Make a choice.", "steps": []}
        source = session([earlier, undated])
        view = build_session_view([source], source)
        prompt, _ = _render_episode_prompt(view, episode(2, 2), [])
        self.assertIn("Make a choice.", prompt)
        self.assertNotIn("TEST[ok]", prompt)

    def test_event_may_not_extend_its_l3_decision_cutoff_into_a_later_arc(self):
        event = {"event_type": "decision_fork", "target": "release", "turn_indices": [1, 3]}
        arcs = [
            {"u_start": 1, "u_end": 2, "stage": "S4", "events": [event], "is_sim": False},
            {"u_start": 3, "u_end": 3, "stage": "S1", "events": [], "is_sim": False},
        ]
        errors = validate_l2_window({"episodes": arcs}, [1, 2, 3])
        self.assertTrue(any("decision cutoff" in error for error in errors))

    def test_fork_inherits_parent_content_without_new_scoring_subject(self):
        parent = session([turn("p", 0, "Only release anonymous copies.", assistant_text="First option: a proof.")], "p")
        child = session([turn("c", 3, "Choose the first option.")], "c",
                        context_path=[{"event_id": "p"}, {"event_id": "c"}])
        view = build_session_view([parent, child], child)
        self.assertEqual(len(view.turns), 1)
        l3, valid = _render_episode_prompt(view, episode(1, 1), [])
        self.assertEqual(valid, {1})
        for prompt in (_render_window_prompt(view, view.turns), l3):
            self.assertIn("INHERITED_READ_ONLY", prompt)
            self.assertIn("Only release anonymous copies.", prompt)
            self.assertIn("First option: a proof.", prompt)
            self.assertIn("Choose the first option.", prompt)

    def test_completed_backend_facts_survive_both_passes_without_a_human_visibility_claim(self):
        steps = [{"tool_name": "exec_command", "command": "pytest -q passed_case", "outcome": "success"},
                 {"tool_name": "exec_command", "command": "pytest -q failed_case", "outcome": "error",
                  "result": {"stderr": "assertion XY failed", "exit_code": 7}},
                 {"tool_name": "exec_command", "command": "generate-sticker", "outcome": "success",
                  "write_paths": ["preview.txt"]}]
        for step in steps:
            step.update(timestamp=ts(1), ended_at=ts(2))
        source = session([turn("a", 0, "try tests", steps=steps), turn("b", 3, "release")])
        view = build_session_view([source], source)
        human_prompt, _ = _render_episode_prompt(view, episode(1, 2), [])
        for prompt in (_render_window_prompt(view, view.turns), human_prompt):
            for fact in ("TEST[ok][backend_returned_only]", "passed_case", "ERR[backend_returned_only]",
                         "failed_case", "assertion XY failed", "exit_code=7", "test=failed",
                         "WRITE[backend_returned_only]", "generate-sticker", "WRITES: preview.txt"):
                self.assertIn(fact, prompt)
            self.assertNotIn("ui_confirmed", prompt)

    def test_pending_record_drops_residual_facts_before_counting_or_formatting(self):
        pending = {"tool_name": "exec_command", "command": "pytest leftover_command", "outcome": "error",
                   "is_error": True, "write_paths": ["never_created.txt"], "error": "stale_diagnostic",
                   "summary": "stale_summary", "receipt_visibility": "pending_at_turn_time",
                   "timestamp": ts(1), "ended_at": ts(2), "result_visible_at": ts(2)}
        entries, stats = _summarize_steps([pending])
        self.assertEqual(entries, [])
        self.assertEqual([stats[k] for k in ("error", "writes", "tests_failed", "tests_passed")], [0, 0, 0, 0])
        self.assertEqual(stats["pending_at_turn_time"], 1)
        source = session([turn("a", 0, "test", steps=[pending]), turn("b", 3, "release")])
        view = build_session_view([source], source)
        prompt, _ = _render_episode_prompt(view, episode(1, 2), [])
        self.assertIn("pending_at_turn_time", prompt)
        for stale in ("leftover_command", "never_created", "stale_diagnostic", "stale_summary", "TEST["):
            self.assertNotIn(stale, prompt)

    def test_presented_result_can_be_proven_by_ui_time_without_ended_at(self):
        step = {"tool_name": "exec_command", "command": "pytest", "timestamp": ts(1),
                "result_visible_at": ts(2), "outcome": "success"}
        source = session([turn("a", 0, "test", steps=[step]), turn("b", 3, "release")])
        view = build_session_view([source], source)
        prompt, _ = _render_episode_prompt(view, episode(1, 2), [])
        self.assertIn("TEST[ok]", prompt)
        self.assertIn("receipt_visibility=ui_confirmed", prompt)

    def test_late_high_signal_steps_and_every_write_are_retained(self):
        steps = [{"tool_name": "exec_command", "command": f"pytest tests/part{i}.py", "outcome": "success"}
                 for i in range(15)]
        steps += [{"tool_name": "exec_command", "command": "write_assets",
                   "write_paths": [f"sheet-{i}.svg" for i in range(11)], "outcome": "success"},
                  {"tool_name": "exec_command", "command": "pytest tests/last_late.py", "outcome": "error",
                   "result": {"stderr": "final-sample-mismatch", "exit_code": 1}}]
        for step in steps:
            step.update(timestamp=ts(1), ended_at=ts(2))
        source = session([turn("a", 0, "review", steps=steps), turn("b", 3, "stop")])
        view = build_session_view([source], source)
        prompt, _ = _render_episode_prompt(view, episode(1, 2), [])
        self.assertIn('"tests_passed": 15', prompt)
        self.assertIn('"tests_failed": 1', prompt)
        self.assertIn("pytest tests/part14.py", prompt)
        self.assertIn("sheet-10.svg", prompt)
        self.assertIn("final-sample-mismatch", prompt)
        self.assertIn("pytest tests/last_late.py", prompt)

    def test_execution_and_mention_are_distinct(self):
        _, stats = _summarize_steps([{"tool_name": "exec_command", "summary": "pytest is installed",
                                      "outcome": "success"}])
        self.assertEqual(stats["tests_passed"], 0)
        for command in ("cat pytest.ini", "which pytest", 'echo "please run pytest later"',
                        "python -m pip install pytest", "pytest --collect-only", "cargo test --no-run",
                        "cat nofile || pytest"):
            step = finish_step(make_step("exec_command", {"cmd": command}, ts(0), "/tmp"), "ok")
            _, stats = _summarize_steps([step])
            self.assertEqual(stats["tests_passed"], 0, command)
        for command in ("pytest tests", "python3 -B -m unittest discover", "cargo test", "go test ./...",
                        "npm run test:unit", "npx playwright test"):
            step = make_step("exec_command", {"cmd": command}, ts(0), "/tmp")
            for outcome, field in (("success", "tests_passed"), ("error", "tests_failed")):
                _, stats = _summarize_steps([{**step, "outcome": outcome}])
                self.assertEqual(stats[field], 1, command)
        compound = make_step("exec_command", {"cmd": "cd folder && pytest"}, ts(0), "/tmp")
        self.assertEqual(_summarize_steps([{**compound, "outcome": "error"}])[1]["tests_failed"], 0)
        self.assertEqual(_summarize_steps([{**compound, "outcome": "success"}])[1]["tests_passed"], 1)

    def test_middle_of_long_human_text_and_all_structured_conditions_survive(self):
        def rendered(middle):
            body = "甲" * 1200 + middle + "乙" * 1200
            source = session([turn("a", 0, body, answer_parts=[{"comment": "x"}] * 8 +
                                   [{"comment": "先核对授权" * 100}])])
            view = build_session_view([source], source)
            return _render_window_prompt(view, view.turns), _render_episode_prompt(view, episode(1, 1), [])[0]

        left, right = rendered("须先核验授权"), rendered("仅检查排版")
        for a, b in zip(left, right):
            self.assertNotEqual(a, b)
            self.assertIn("须先核验授权", a)
            self.assertIn("先核对授权" * 100, b)

    def test_only_an_exact_copy_of_verified_large_machine_output_is_folded(self):
        payload = "metric=0x23\n" * 4000
        digest = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
        step = {"tool_name": "exec_command", "timestamp": ts(1), "ended_at": ts(2),
                "outcome": "success", "result_ref": {"sha256": digest, "bytes": len(payload) + 2}}
        def rendered(body):
            text = f"Begin instructions.\n```log\n{body}```\nKeep the release gate closed."
            source = session([turn("a", 0, "run", steps=[step]), turn("b", 5, text)])
            view = build_session_view([source], source)
            return _render_window_prompt(view, view.turns)
        folded = rendered(payload)
        self.assertIn("已折叠原样粘贴", folded)
        self.assertTrue(all(t in folded for t in ("Begin instructions.", "Keep the release gate closed.")))
        authored = payload.replace("metric=0x23", "change the release criterion here", 1)
        self.assertIn(authored, rendered(authored))
        source = session([turn("a", 0, "run", steps=[step]), turn("b", 5, payload)])
        self.assertIn("已折叠原样粘贴", build_session_view([source], source).turns[1].user_text)

    def test_unbound_legacy_manifest_hashes_actual_inputs_and_bound_manifest_rejects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            canon = d / "canonical_sessions.jsonl"
            raw = d / "raw_telemetry.json"
            manifest = d / "manifest.json"
            canon.write_text('{"x":1}\n')
            manifest.write_text('{"files":{}}')
            first = load_snapshot_sessions(d)[2]
            canon.write_text('{"x":2}\n')
            self.assertNotEqual(first, load_snapshot_sessions(d)[2])
            raw.write_text("{}")
            digests = {f.name: {"sha256": hashlib.sha256(f.read_bytes()).hexdigest()} for f in (canon, raw)}
            manifest.write_text(json.dumps({"files": digests}))
            self.assertEqual(load_snapshot_sessions(d)[2], hashlib.sha256(manifest.read_bytes()).hexdigest())
            raw.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_snapshot_sessions(d)


if __name__ == "__main__":
    unittest.main()
