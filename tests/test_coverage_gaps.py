"""Signatures shared with other clients can create false positive coverage."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from parsers.registry import collect


class CoverageGaps(unittest.TestCase):
    def test_overlapping_native_signatures_keep_their_own_source(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "home"
            stamp = "2026-11-20T03:00:00Z"
            sources = {
                ".copilot/session-state/c/events.jsonl": [
                    {"type":"session.start", "timestamp":stamp, "data":{"sessionId":"c"}},
                    {"type":"user.message", "timestamp":stamp, "data":{"content":"hello"}},
                ],
                ".qwen/projects/p/chats/q.jsonl": [
                    {"type":"user", "sessionId":"q", "uuid":"u", "parentUuid":None,
                     "timestamp":stamp, "provenance":"real_user",
                     "message":{"role":"user", "parts":[{"text":"hello"}]}},
                ],
                ".qoder/projects/p/q.jsonl": [
                    {"type":"session_meta", "sessionId":"s", "data":{"meta_type":"session_info","content":{"mode":"agent"}}},
                    {"type":"user","sessionId":"s","timestamp":stamp,"message":{"role":"user","content":"hello"}},
                ],
                "other/sessions/real.jsonl": [
                    {"type":"user","sessionId":"r","uuid":"u","parentUuid":None,"timestamp":stamp,
                     "message":{"role":"user","content":"real Claude-format question"}},
                ],
            }
            for relative, entries in sources.items():
                path = home / relative
                path.parent.mkdir(parents=True)
                path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
            sessions, report = collect(home, [], Path(directory) / "out")
            self.assertCountEqual([(s["client"],s["turns"][0]["user_text"]) for s in sessions], [
                ("github_copilot_cli","hello"), ("qwen_code","hello"), ("qoder_ide","hello"),
                ("claude_code","real Claude-format question")])
            self.assertFalse(report["discovery"]["unresolved"])

    def test_hermes_remote_and_named_peer_stay_unattributed(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "home"
            database = home / ".hermes" / "state.db"
            database.parent.mkdir(parents=True)
            conn = sqlite3.connect(database)
            with conn:
                conn.execute("CREATE TABLE sessions (id TEXT, source TEXT, created_source TEXT, user_id TEXT, started_at REAL, parent_session_id TEXT, chat_id TEXT)")
                conn.execute("CREATE TABLE messages (id INTEGER, session_id TEXT, role TEXT, content TEXT, timestamp REAL, tool_calls TEXT, tool_call_id TEXT)")
                conn.executemany("INSERT INTO sessions VALUES (?, ?, ?, ?, 1000000, NULL, NULL)", [
                    ("local", "cli", "cli", None), ("remote", "telegram", None, None),
                    ("peer", "cli", "cli", "nonlocal-actor"), ("resumed", "tui", "discord", None),
                ])
                for sid in ("local", "remote", "peer", "resumed"):
                    conn.executemany("INSERT INTO messages VALUES (?, ?, ?, ?, 1795143600, NULL, NULL)",
                                     [(1, sid, "user", "question"), (2, sid, "assistant", "reply")])
            conn.close()
            for extras in ([], [database]):
                sessions, _ = collect(home, extras, Path(directory) / "out")
                self.assertEqual({s["session_id"] for s in sessions}, {"local", "remote", "peer", "resumed"})
                self.assertEqual({s["session_id"] for s in sessions if s.get("ownership_status") != "unverified"},
                                 {"local"})
                self.assertTrue(all(s.get("ownership_reason") == "hermes_actor_not_established" for s in sessions
                                    if s["session_id"] != "local"))
