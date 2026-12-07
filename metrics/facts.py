"""Shared physical units. All paths are lexical; no files are opened at aggregation time."""
import ntpath
import posixpath
import re
from datetime import datetime
from functools import lru_cache

TOKEN_FIELDS = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")
_WIN_ABS = re.compile(r"^[A-Za-z]:[\\/]|^\\\\[^\\]+[\\/][^\\]+")


def _is_windows_path(value):
    return isinstance(value, str) and bool(_WIN_ABS.match(value))


@lru_cache(maxsize=65536)
def instant(value):
    if value is None or value == "":
        return None
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Canonical timestamps must include a timezone")
    return dt


def ratio(count, total):
    return count / total if total else None


def outcome(step):
    state = step.get("outcome")
    if state in {"pending", "unknown", "unobserved", "missing"}:
        return "unknown"
    if step.get("is_error") is True or state in {"error", "failed", "failure"}:
        return "error"
    if state == "success" or step.get("is_error") is False:
        return "success"
    return "unknown"


def normalize_path(path, workspace, home):
    if not path or not isinstance(path, str):
        return None
    if path.startswith("file://"):
        path = path[7:]
        if re.match(r"^/[A-Za-z]:/", path):
            path = path[1:]
    elif path.startswith("file:/"):
        path = path[5:]
    windows = _is_windows_path(path) or _is_windows_path(workspace) or _is_windows_path(home)
    if path == "~" or path.startswith(("~/", "~\\")):
        if not home:
            return None
        tail = path[2:] if len(path) > 1 else ""
        path = ntpath.join(home, tail) if windows else posixpath.join(home, tail)
    if windows:
        if not _is_windows_path(path):
            if not workspace:
                return None
            path = ntpath.join(workspace, path)
        norm = ntpath.normpath(path).replace("\\", "/")
        if len(norm) >= 2 and norm[1] == ":":
            norm = norm[0].upper() + norm[1:]
        return norm
    if not posixpath.isabs(path):
        if not workspace:
            return None
        path = posixpath.join(workspace, path)
    return posixpath.normpath(path)


def paths_for(step, kind, workspace, home):
    key = kind + "_paths"
    if key in step:
        paths = step[key] or []
    elif kind == "write" and step.get("is_write"):
        paths = step.get("target_paths", [])
    elif kind == "read" and step.get("category") == "read":
        paths = step.get("target_paths", [])
    else:
        paths = []
    normalized = (normalize_path(path, workspace, home) for path in paths)
    return sorted({path for path in normalized if path})
