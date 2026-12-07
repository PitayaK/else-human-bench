import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from parsers import claude_code, kimi_code


def put_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def claude(kind, second, content, **metadata):
    return dict(type=kind, timestamp=f"2026-06-01T00:00:{second:02d}Z", cwd="/work", **metadata,
                message=dict(role=kind, content=content))


def billed(row, message_id, output):
    row["message"].update(model="local", id=message_id, usage=dict(
        input_tokens=11, cache_read_input_tokens=100, cache_creation_input_tokens=2, output_tokens=output))
    return row


class ClaudeTest(unittest.TestCase):
    def test_streaming_identity_and_origin(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            path = home / ".claude/projects/project/main.jsonl"
            call = dict(type="tool_use", name="Write", id="call", input={"file_path": "docs/plan.md"})
            records = [
                claude("user", 0, "<system-reminder>CLAUDE.md</system-reminder>", isMeta=True),
                billed(claude("assistant", 1, "preexisting prefix"), "unattributed", 1),
                claude("user", 2, [{"type":"image","source":{"type":"base64","data":"opaque"}}], uuid="human"),
                billed(claude("assistant", 3, [call]), "stream", 5),
                billed(claude("assistant", 4, [call, {"type":"text", "text":"done"}]), "stream", 7),
                claude("user", 5, [dict(type="tool_result", tool_use_id="call", content="denied", is_error=True)]),
                claude("user", 6, "task notification", origin={"kind":"task-notification"}),
                claude("user", 7, "compact", isCompactSummary=True),
                claude("assistant", 8, [{"type":"text", "text":"sidechain"}], isSidechain=True),
            ]
            put_rows(path, records)
            put_rows(path.parent / "abc/subagents/agent-1.jsonl", records)
            with path.open("a") as f:
                f.write('{"interrupted"')
            audit = {}
            s, = list(claude_code.parse(home, audit))
            turn, = s["turns"]
            self.assertEqual([audit[k] for k in ("files_discovered", "subagent_files", "invalid_json_lines",
                                                  "streaming_usage_rows_removed")], [2, 1, 1, 1])
            self.assertEqual(s["unattributed_usage_by_message"]["unattributed"]["total_tokens"], 114)
            self.assertEqual(turn["usage"]["total_tokens"], 120)
            self.assertEqual(turn["user_message_id"], "human")
            self.assertEqual(s["source_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(turn["image_count"], 1)
            self.assertEqual(turn["assistant_text"], "done")
            self.assertEqual(turn["duration_sec"], 3.0)
            step, = turn["steps"]
            self.assertEqual((step["call_id"], step["outcome"], step["is_error"]), ("call", "error", True))

    def test_main_format_machine_seed_and_followup(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            folder = home / ".claude/projects/example"
            put_rows(folder / "origin.jsonl", [
                claude("user", 1, "delegate"),
                claude("assistant", 2, [dict(type="tool_use", id="t", name="client_spawn_task",
                                              input={"prompt":"agent-generated seed"})])])
            put_rows(folder / "child.jsonl", [
                claude("user", 3, "agent-generated seed"), claude("user", 4, "my real follow-up")])
            put_rows(folder / "background.jsonl", [claude("user", 5, "agent-generated seed")])
            audit = {}
            s = {s["session_id"]:s for s in claude_code.parse(home, audit)}
            self.assertEqual(set(s), {"origin", "child"})
            self.assertEqual([t["user_text"] for t in s["child"]["turns"]], ["my real follow-up"])
            self.assertEqual(audit["agent_seed_only_sessions"], 1)

    def test_shared_message_ids_are_available_to_cross_file_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / ".claude/projects/example"
            prefix = [claude("user", 1, "hello", uuid="human"), billed(claude("assistant", 2, "ok"), "id", 5)]
            for branch in ("main", "fork"):
                put_rows(folder / (branch + ".jsonl"), prefix + [claude("user", 3, branch)])
            audit = {}
            sessions = list(claude_code.parse(Path(d), audit))
            self.assertEqual(len(sessions), 2)
            self.assertEqual(audit["per_file_distinct_usage_ids"], 2)
            self.assertEqual(audit["distinct_usage_ids_across_files"], 1)
            self.assertTrue(all("id" in s["turns"][0]["usage_by_message"] for s in sessions))


def wire(kind, offset, **fields):
    return dict(type=kind, time=1780272000000+offset*1000, agentId="main", **fields)


def loop(kind, offset, **fields):
    return wire("context.append_loop_event", offset, event={"type":kind, **fields})


class KimiTest(unittest.TestCase):
    def test_main_single_turn_and_mirrored_views(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            folder = home / ".kimi-code/sessions/workspace/session_example"
            path = folder / "agents/main/wire.jsonl"
            u = dict(inputOther=3, inputCacheRead=19, inputCacheCreation=0, output=2)
            measured = wire("usage.record", 4, usage=u, usageScope="turn")
            put_rows(path, [
                {"type":"metadata", "protocol_version":"1.5"}, wire("profile.bind", 0, modelAlias="test"),
                wire("prompt.accepted", 1, promptId="prompt"),
                wire("turn.prompt", 2, origin={"kind":"user"}, input=[dict(type="text",text="please edit")]),
                wire("context.append_message", 2, message={"role":"user", "content":"ignored mirror"}),
                wire("context.append_message", 2, message={"role":"user", "origin":{"kind":"injection", "variant":"agents_md"}}),
                loop("tool.call", 3, toolCallId="x", name="Edit", args={"path":"README.md"}),
                loop("tool.result", 4, toolCallId="x", result={"output":"Exit code: 1\n(sample from file content)"}),
                loop("step.end", 4, usage=u), measured, loop("content.part", 5, part={"type":"text", "text":"done"}),
                wire("turn.ended", 6, durationMs=4000),
                wire("turn.prompt", 7, origin={"kind":"task"}, input=[dict(type="text",text="background")]),
                wire("usage.record", 8, usage=u), loop("tool.call", 8, toolCallId="bg", name="Read",args={"path":"a"}),
            ])
            (folder / "state.json").write_text(json.dumps({"id":"session_example","cwd":"/work"}))
            put_rows(folder / "agents/agent-0/wire.jsonl", [wire("turn.prompt", 0, origin={"kind":"user"}, input="agent")])
            audit = {}
            session, = list(kimi_code.parse(home, audit))
            turn, = session["turns"]
            step, = turn["steps"]
            self.assertEqual(turn["usage"]["total_tokens"], 24)
            self.assertEqual(turn["user_message_id"], "prompt")
            self.assertEqual(turn["assistant_text"], "done")
            self.assertEqual(turn["duration_sec"], 4)
            self.assertEqual(step["outcome"], "success")
            self.assertEqual(step["write_paths"], ["/work/README.md"])
            self.assertEqual((audit["subagent_wires"], audit["unattributed_tool_calls"]), (1, 1))

    def test_composer_steering_and_builtin_skill(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            p = home / ".kimi-code/sessions/w/s/agents/main/wire.jsonl"
            slash = dict(kind="skill_activation", trigger="user-slash", skillName="mcp-config", skillSource="builtin")
            meta = [{"display_text":"the original prompt", "kimi_code_composer":{"attachments":[{"path":"/image.png"}]}}]
            put_rows(p, [
                wire("turn.prompt", 1, origin=slash, input="User activated skill + generated body"),
                wire("turn.steer", 2, origin={"kind":"user","clientMetadata":meta},
                     input=[{"type":"image_url", "imageUrl":{"url":"data:image/png;base64,..."}}, {"type":"text","text":"expanded"}]),
            ])
            s, = list(kimi_code.parse(home, {}))
            first, second = s["turns"]
            self.assertEqual(first["builtin_slash_command"], "mcp-config")
            self.assertEqual(first["user_text"], "/mcp-config")
            self.assertEqual(second["user_text"], "the original prompt")
            self.assertEqual(second["image_count"], 1)
            self.assertEqual(second["attached_files"], ["/image.png"])


if __name__ == "__main__":
    unittest.main()
