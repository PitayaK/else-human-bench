"""Read external payloads only for execution evidence available at the decision."""
import json
from pathlib import Path
import tempfile
import unittest

from pipeline.evidence_store import create_store, FILENAME
from semantic.context_builder import SnapshotEvidence, _summarize_steps, build_session_view, load_snapshot_sessions
from semantic.l3_judge import _render_episode_prompt


def stamp(i):
    return f"2026-08-01T00:{i:02d}:00Z"


def record(step):
    return {"client": "sample", "session_id": "test", "turns": [
        {"event_id": "t1", "timestamp": stamp(0), "user_text": "Check the plan.", "steps": [step]},
        {"event_id": "t2", "timestamp": stamp(4), "user_text": "Pause publication."},
    ]}


def judge_input(step, reader):
    s = record(step)
    view = build_session_view([s], s, evidence=reader)
    ep = {"u_start": 1, "u_end": 2, "stage": "S4", "ep_uid": "test:gate"}
    return _render_episode_prompt(view, ep, [])[0]


class RecordedTestRuns(unittest.TestCase):
    def test_node_program_options_and_script_arguments(self):
        for cmd in ("node --test", "node --test foo.test.js", "node --require loader --test foo.test.js",
                    "node --conditions=local --test", "node --test-reporter spec --test"):
            _, stats = _summarize_steps([{"tool_name": "Shell", "command": cmd, "outcome": "success"}])
            self.assertEqual(stats["tests_passed"], 1, cmd)
        for cmd in ("node foo.js --test", "node -e 'run(\"--test\")'", "node -e hi --test",
                    "node --eval=hello --test", "node --test --help", "node --test --list", "echo node --test"):
            _, stats = _summarize_steps([{"tool_name": "Shell", "command": cmd, "outcome": "success"}])
            self.assertEqual(stats["tests_passed"], 0, cmd)
        _, stats = _summarize_steps([{"tool_name": "Shell", "command": "node --test", "outcome": "unknown"}])
        self.assertEqual(stats["tests_passed"], 0)

    def test_node_pipeline_uses_native_summary_and_separates_shell_outcome(self):
        command = "cd fixture && node --test tests/*.js 2>&1 | grep -E 'pass|fail' | head -15"
        for counts, tally, verdict in (("ℹ pass 4\nℹ fail 0\n", "tests_passed", "passed"),
                                      ("ℹ pass 4\nℹ fail 2\n", "tests_failed", "failed"),
                                      ("# tests 6\n# pass 4\n# fail 2\n", "tests_failed", "failed")):
            step = {"tool_name": "Shell", "command": command, "outcome": "success", "result": counts}
            entries, stats = _summarize_steps([step])
            self.assertEqual(stats[tally], 1)
            self.assertEqual(entries[0]["outcome"], "success")
            self.assertEqual(entries[0]["test_result"], verdict)
        for cmd, output in ((command, "ℹ pass 9\nℹ fail 0\nℹ tests 1\n"),
                            (command, "ℹ pass 1\nℹ fail 0\nℹ fail 2\n"),
                            (command, "all good"), (command, "ℹ pass 0\nℹ fail 0\n"),
                            ("echo 'node --test' | tail -8", "ℹ pass 1\nℹ fail 0"),
                            ("node --test | tail -8 saved.log", "ℹ pass 1\nℹ fail 0"),
                            ("node --test | sed 's/fail 9/fail 0/'", "ℹ pass 1\nℹ fail 0"),
                            ("node --test | tail -8; echo fake", "ℹ pass 1\nℹ fail 0")):
            _, stats = _summarize_steps([{"tool_name": "Shell", "command": cmd, "outcome": "success", "result": output}])
            self.assertEqual(stats["tests_passed"] + stats["tests_failed"], 0, cmd)

    def test_external_fields_read_after_cutoff_validation_and_missing_portable_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / FILENAME
            large = "unused bulk stdout " * 700
            command = "node --test cases.js 2>&1 | tail -10"
            with create_store(sidecar) as writer:
                step = writer.pack({"tool_name": "Shell", "arguments": {"cmd": command, "unrelated": large},
                                    "result": {"stderr": "native fixture diagnostic", "exit_code": 7,
                                               "output": large + "\nℹ tests 3\nℹ pass 1\nℹ fail 2\n"},
                                    "timestamp": stamp(1), "ended_at": stamp(2), "outcome": "error"})
            self.assertTrue({"result_ref", "arguments_ref"} <= step.keys())
            (root / "canonical_sessions.jsonl").write_text(json.dumps(record(step)) + "\n")
            _, _, complete_digest = load_snapshot_sessions(root)
            reader = SnapshotEvidence(root)
            text = judge_input(step, reader)
            for fact in ("backend_returned_only", command, "native fixture diagnostic", "exit_code=7", "test=failed"):
                self.assertIn(fact, text)
            self.assertNotIn("unused bulk stdout", text)
            # If a not-yet-available reference is opened, its nonexistent digest raises.
            broken = {**step, "result_ref": {**step["result_ref"], "sha256": "0" * 64},
                      "arguments_ref": {**step["arguments_ref"], "sha256": "0" * 64}}
            for hidden in ({**broken, "ended_at": stamp(9)}, {**broken, "result_visible_at": stamp(9)},
                           {**broken, "receipt_visibility": "pending_at_turn_time"}):
                prompt = judge_input(hidden, reader)
                self.assertIn("pending_at_turn_time", prompt)
                self.assertNotIn("exit_code", prompt)
            with self.assertRaisesRegex(ValueError, "tool evidence"):
                judge_input(broken, reader)
            sidecar.rename(root / "withheld.sqlite")
            _, _, portable_digest = load_snapshot_sessions(root)
            self.assertNotEqual(portable_digest, complete_digest)
            prompt = judge_input(step, SnapshotEvidence(root))
            self.assertIn("outcome=error", prompt)
            self.assertIn("backend_returned_only", prompt)
            self.assertIn("external_payload_missing=", prompt)
            self.assertNotIn("native fixture diagnostic", prompt)
            self.assertNotIn("test=failed", prompt)


if __name__ == "__main__":
    unittest.main()
