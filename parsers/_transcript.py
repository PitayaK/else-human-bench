"""Read-only wire-format helpers shared by the Claude Code and Kimi Code adapters."""
import json
from datetime import datetime, timezone


def count(audit, name, n=1):
    audit[name] = audit.get(name, 0) + n


def rows(path, audit, *, hasher=None, with_line_number=False):
    """Bound a read to the initial file size, including during concurrent appends."""
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            remaining = stream.tell()
            stream.seek(0)
            line_number = 0
            while remaining:
                line = stream.readline(remaining)
                if not line:
                    break
                line_number += 1
                remaining -= len(line)
                if hasher is not None:
                    hasher.update(line)
                try:
                    obj = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    count(audit, "invalid_json_lines")
                    continue
                if isinstance(obj, dict):
                    yield (line_number, obj) if with_line_number else obj
                else:
                    count(audit, "non_object_lines")
    except OSError as err:
        audit.setdefault("unreadable_files", []).append({"path": str(path), "reason": type(err).__name__})


def utc(value):
    try:
        if isinstance(value, (int, float)):
            dt = datetime.fromtimestamp(value / (1000 if value > 10**11 else 1), timezone.utc)
        elif isinstance(value, str):
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                return None
        else:
            return None
        return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")
    except (OverflowError, ValueError, OSError):
        return None


def touch(turn, ts):
    if ts and ts >= (turn.get("ended_at") or turn.get("timestamp") or ""):
        turn["ended_at"] = ts


def decision_gate(owner, kind, ident, ts, *, call_id=None, locator=None):
    """Keep even a still-open question or approval. A tool receipt alone is not human release."""
    gate = dict(kind=kind, id=ident, requested_at=ts, resolved_at=None, human_resolution=None)
    if call_id:
        gate["call_id"] = call_id
    if locator:
        gate["source_locator"] = locator
    if owner is not None:
        owner.setdefault("human_gates", []).append(gate)
    return gate


def resolve_gate(gate, ts, *, human=None, decision=None, locator=None):
    if ts and gate["requested_at"] and ts >= gate["requested_at"]:
        gate.update(resolved_at=ts, human_resolution=human)
        if decision is not None:
            gate["decision"] = decision
        if locator:
            gate["result_locator"] = locator


def close_turn(turn):
    start = datetime.fromisoformat(turn["timestamp"])
    end = datetime.fromisoformat(turn.setdefault("ended_at", turn["timestamp"]))
    turn["duration_sec"] = (end - start).total_seconds()


def add_text(turn, fragment, timestamp=None, message_id=None, parent_id=None):
    """Keep ordered visible messages, including their full text and native edges when recorded."""
    if not isinstance(fragment, str) or not fragment:
        return
    turn["assistant_text"] += ("\n" if turn["assistant_text"] else "") + fragment
    message = {"role": "assistant", "text": fragment, "timestamp": timestamp}
    if message_id:
        message["id"] = message_id
    if parent_id:
        message["parent_id"] = parent_id
    turn.setdefault("messages", []).append(message)


def parts(content):
    """Return actual text, image count and exposed attachment paths; skip inline bytes."""
    if isinstance(content, str):
        return content, 0, []
    texts, paths, images = [], [], 0
    for block in content if isinstance(content, list) else ():
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            texts.append(block["text"])
        if kind in ("image", "image_url", "document", "file"):
            images += kind in ("image", "image_url")
            source = block.get("source") or block.get("imageUrl") or {}
            candidate = block.get("path") or block.get("file_path")
            if isinstance(source, dict):
                candidate = candidate or source.get("path") or source.get("file_path")
                url = source.get("url")
                if isinstance(url, str) and url.startswith("file://"):
                    from urllib.parse import unquote, urlsplit
                    candidate = candidate or unquote(urlsplit(url).path)
            if isinstance(candidate, str) and candidate:
                paths.append(candidate)
    return "\n".join(texts), images, list(dict.fromkeys(paths))


def add_usage(total, measured):
    for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens", "total_tokens"):
        total[k] = (total.get(k) or 0) + measured[k]
    total.update(is_exact_split=True, is_observed=True)
