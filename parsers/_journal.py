"""Small shared operations for append-only native chat journals."""
import json
from pathlib import Path

from ._transcript import close_turn
from .common import usage


def header_rows(head):
    for line in head.splitlines():
        try:
            record = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(record, dict):
            yield record


def data_roots(home, default, *variables):
    """Honor a live caller's configured data root without escaping a frozen fixture."""
    import os
    roots = {home / default}
    if home.resolve() == Path.home().resolve():
        for name in variables:
            value = os.environ.get(name)
            if value and Path(value).is_absolute():
                roots.add(Path(value))
    return sorted(roots)


def add_counts(target, addition):
    fields = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")
    if not target["is_observed"]:
        target.update({k: addition[k] for k in (*fields, "total_tokens", "is_exact_split", "is_observed")})
    elif target["is_exact_split"] and addition["is_exact_split"]:
        for key in (*fields, "total_tokens"):
            target[key] += addition[key]
    else:
        target.update(usage(None, None, None, None, target["total_tokens"] + addition["total_tokens"], False))


def observed_until(turn, ts):
    if ts and turn["timestamp"] and ts >= (turn.get("ended_at") or turn["timestamp"]):
        turn["ended_at"] = ts


def grouped_sessions(meta, turns, audit):
    """Never date a missing human input from adjacent model activity or a file mtime."""
    from ._transcript import count
    for dated in (True, False):
        group = [t for t in turns if bool(t["timestamp"]) == dated]
        if not group:
            continue
        for t in group:
            if dated:
                close_turn(t)
        if not dated:
            count(audit, "undated_human_turns", len(group))
        yield dict(**meta, turns=group, time_status="dated" if dated else "undated",
                   started_at=min(t["timestamp"] for t in group) if dated else None,
                   ended_at=max(t["ended_at"] for t in group) if dated else None)
