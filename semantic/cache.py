"""Versioned local SQLite checkpoint cache for L2 & L3 semantic evaluations."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from pipeline.file_lock import exclusive_lock
from pipeline.redaction import REDACTION_VERSION, redact_data, redact_text


def _cache_key(*parts: str) -> tuple[str, ...]:
    # Normal model labels and digests stay stable. A legacy secret-bearing identifier
    # cannot be stored verbatim or collide with another identifier after masking.
    return tuple(s if redact_text(s) == s else "redacted-key-" + hashlib.sha256(s.encode()).hexdigest()
                 for s in parts)


def _readonly(path: Path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True,
                           timeout=30.0, check_same_thread=False)


def _cache_format(path: Path) -> tuple[bool, bool]:
    """Inspect only checkpointed pages; SQLite must never create source-side journals."""
    try:
        with closing(_readonly(path)) as db:
            tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            current = ("privacy_policy" in tables and
                       db.execute("SELECT version FROM privacy_policy").fetchall() == [(REDACTION_VERSION,)])
            columns = {row[1] for row in db.execute("PRAGMA table_info(entries)")}
            compatible = {"stage_kind", "manifest_sha256", "spec_version", "judge_model", "prompt_sha256",
                          "target_key", "payload_json", "meta_json", "created_at"} <= columns
            return current and compatible, compatible
    except sqlite3.DatabaseError:
        return False, False


_FIND_ENTRY = """
    SELECT payload_json, meta_json FROM entries
    WHERE stage_kind=? AND manifest_sha256=? AND spec_version=?
      AND judge_model=? AND prompt_sha256=? AND target_key=?
"""


class SemanticCache:
    """Stores versioned L2/L3 LLM results keyed by snapshot, spec, model, prompt, and target."""

    def __init__(self, path: Path | str):
        requested = Path(path)
        if redact_text(str(requested.resolve())) != str(requested.resolve()):
            raise ValueError("Choose a cache path without credential-like text.")
        requested.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._legacy = []
        # Serialize only database selection, schema creation and policy publication.
        # Normal readers/writers use SQLite WAL and its own locking thereafter.
        with (requested.parent / ".semantic-cache-init.lock").open("ab") as lock, exclusive_lock(lock):
            self.path = requested
            suffix = 0
            try:
                while self.path.exists() or any(Path(str(self.path) + end).exists() for end in ("-wal", "-journal", "-shm")):
                    current, legacy = _cache_format(self.path)
                    if current:
                        break
                    if legacy:
                        # Journals carry whole database pages. Never write beside a row
                        # which may contain plaintext from an earlier privacy policy.
                        self._legacy.append(_readonly(self.path))
                    suffix += 1
                    extra = f"-{suffix}" if suffix > 1 else ""
                    self.path = requested.with_name(f"{requested.stem}.{REDACTION_VERSION}{extra}{requested.suffix}")
                new_db = not self.path.exists()
                self._conn = sqlite3.connect(str(self.path), timeout=30.0, check_same_thread=False)
                if new_db:
                    self._initialize()
                self._conn.execute("PRAGMA journal_mode=WAL")
            except Exception:
                for source in self._legacy:
                    source.close()
                if hasattr(self, "_conn"):
                    self._conn.close()
                raise

    def _initialize(self):
        # Publish the marker in the main DB before switching to WAL, so an immutable
        # reader can identify this file even while other processes have active WAL pages.
        self._conn.execute("CREATE TABLE privacy_policy (version TEXT PRIMARY KEY)")
        self._conn.execute("INSERT INTO privacy_policy VALUES (?)", (REDACTION_VERSION,))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entries (
                stage_kind TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL,
                spec_version TEXT NOT NULL,
                judge_model TEXT NOT NULL,
                prompt_sha256 TEXT NOT NULL,
                target_key TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                meta_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (
                    stage_kind,
                    manifest_sha256,
                    spec_version,
                    judge_model,
                    prompt_sha256,
                    target_key
                )
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
        for source in self._legacy:
            source.close()

    def __enter__(self) -> "SemanticCache":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def get(
        self,
        *,
        stage_kind: str,
        manifest_sha256: str,
        spec_version: str,
        judge_model: str,
        prompt_sha256: str,
        target_key: str,
    ) -> tuple[dict, dict] | None:
        parts = (stage_kind, manifest_sha256, spec_version, judge_model, prompt_sha256, target_key)
        with self._lock:
            row = self._conn.execute(_FIND_ENTRY, _cache_key(*parts)).fetchone()
            for source in reversed(self._legacy):
                if row is not None:
                    break
                row = source.execute(_FIND_ENTRY, parts).fetchone()
        if row is None:
            return None
        try:
            payload, metadata = json.loads(row[0]), json.loads(row[1])
        except (ValueError, TypeError):
            return None
        if not isinstance(payload, dict) or not isinstance(metadata, dict):
            return None
        # Older databases remain untouched. Work with redacted copies on a legacy hit.
        return redact_data(payload), redact_data(metadata)

    def put(
        self,
        *,
        stage_kind: str,
        manifest_sha256: str,
        spec_version: str,
        judge_model: str,
        prompt_sha256: str,
        target_key: str,
        payload: dict,
        meta: dict | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO entries (
                    stage_kind,
                    manifest_sha256,
                    spec_version,
                    judge_model,
                    prompt_sha256,
                    target_key,
                    payload_json,
                    meta_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    *_cache_key(stage_kind, manifest_sha256, spec_version, judge_model, prompt_sha256, target_key),
                    json.dumps(redact_data(payload), ensure_ascii=False, sort_keys=True),
                    json.dumps(redact_data(meta or {}), ensure_ascii=False, sort_keys=True),
                    now,
                ),
            )
            self._conn.commit()

    def count(self, stage_kind: str | None = None) -> int:
        if stage_kind:
            row = self._conn.execute("SELECT COUNT(*) FROM entries WHERE stage_kind = ?", (stage_kind,)).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) FROM entries").fetchone()
        return int(row[0]) if row else 0
