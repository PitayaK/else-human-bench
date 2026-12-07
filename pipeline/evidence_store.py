"""Content-addressed local storage for large, visible tool arguments and receipts."""
import hashlib
import json
import sqlite3
import zlib
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path

from .redacted_identity import redact_record

FILENAME = "tool_evidence.sqlite"
INLINE_BYTES = 8192


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


class EvidenceWriter:
    def __init__(self, connection):
        self.db = connection
        self.stored = set()
        self.redaction_counts = Counter()

    def pack(self, obj):
        """Return the published record. The in-memory object remains available to M."""
        return self._pack_clean(redact_record(obj, self.redaction_counts))

    def _pack_clean(self, obj):
        if isinstance(obj, list):
            return [self._pack_clean(v) for v in obj]
        if not isinstance(obj, dict):
            return obj
        result = {}
        for key in sorted(obj):
            value = obj[key]
            if key in {"arguments", "result"} and "tool_name" in obj:
                blob = _encode(value)
                if len(blob) >= INLINE_BYTES:
                    sha = hashlib.sha256(blob).hexdigest()
                    if sha not in self.stored:
                        self.db.execute("INSERT INTO payloads VALUES (?, ?, ?)",
                                        (sha, len(blob), zlib.compress(blob, level=3)))
                        self.stored.add(sha)
                    result[key + "_ref"] = {"sha256": sha, "bytes": len(blob)}
                else:
                    result[key] = value
            else:
                result[key] = self._pack_clean(value)
        return result


@contextmanager
def create_store(path):
    path = Path(path)
    path.touch(mode=0o600, exist_ok=False)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE payloads (sha256 TEXT PRIMARY KEY, bytes INTEGER NOT NULL, "
                   "compressed BLOB NOT NULL) WITHOUT ROWID")
        with db:
            yield EvidenceWriter(db)


@contextmanager
def open_store(snapshot):
    path = (Path(snapshot) / FILENAME).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        yield db


def read_field(step, field, db):
    """Read an original tool payload from either schema version and verify its digest."""
    if field not in {"arguments", "result"}:
        raise ValueError("Expected arguments or result")
    if field in step:
        return step[field]
    ref = step.get(field + "_ref")
    if ref is None:
        return None
    row = db.execute("SELECT bytes, compressed FROM payloads WHERE sha256=?", (ref["sha256"],)).fetchone()
    if row is None:
        raise ValueError("Missing referenced tool evidence")
    body = zlib.decompress(row[1])
    if len(body) != row[0] or len(body) != ref["bytes"] or hashlib.sha256(body).hexdigest() != ref["sha256"]:
        raise ValueError("Tool evidence checksum mismatch")
    return json.loads(body)
