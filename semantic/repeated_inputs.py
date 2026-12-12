"""Local, time-ordered evidence of repeated human inputs. Never a verdict."""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
from itertools import groupby
from pathlib import PurePosixPath
import re
from typing import NamedTuple

from metrics.assets import FORCED, METHOD_ASSETS, _requests, declared_skills, indexed_unquoted_lines, persistent_script
from pipeline.context import identity_scope, submission_time


class PriorInputMatch(NamedTuple):
    # Source references stay local. Only the fixed description goes to the judge.
    session_key: tuple[str, str]
    turn_index: int
    description: str


def _fingerprints(turn):
    """Match whole inputs with differing attachments, or identical lines among changed text."""
    text = (turn.get("user_text") or "").strip()
    if not text or "[REDACTED:" in text:
        return
    files = sorted({s.strip() for s in (turn.get("attached_files") or [])
                    if isinstance(s, str) and s.strip()})
    if files and all("[REDACTED:" not in s for s in files):
        yield "全文相同，附件引用不同", sha256(text.encode()).digest(), tuple(files)
    # Keep a common fingerprint for a method that moves within the message.
    # A position is only a pointer into the current input. Keep the other
    # material out of the fingerprint key so it can differ across batches.
    if "\n" not in text:
        return
    lines = text.splitlines()
    bounded = len(text) <= 32768 and len(lines) <= 80
    for current, plain in indexed_unquoted_lines(text):
        line = plain.strip()
        if not line or not any(c.isalpha() for c in line):
            continue
        if current == 1:
            label = "首行"
        elif current == len(lines):
            label = "末行"
        elif bounded and 12 <= len(line) <= 1200:
            label = f"第{current}行"
        else:
            continue
        rest = "\n".join(lines[:current-1] + lines[current:]).strip()
        if rest:
            yield f"{label}相同，其余文字不同", sha256(line.encode()).digest(), sha256(rest.encode()).digest()


def _submissions(sessions):
    for session in sessions:
        if (session.get("is_system_noise") or session.get("headless_exec")
                or session.get("ownership_status") in {"unknown", "unverified", "unassigned"}
                or session.get("text_observed") is False):
            continue
        key = (session["client"], session["session_id"])
        scope = (session["client"], identity_scope(session))
        for i, turn in enumerate(session.get("turns") or [], 1):
            if (turn.get("possible_text_sources") or turn.get("delegated_predecessor")
                    or turn.get("auto_injected") or turn.get("answer_parts")
                    or turn.get("actor", "human") not in {"human", "user"}
                    or turn.get("text_observed") is False
                    or turn.get("user_text_status") in {"metadata_only", "source_truncated", "unknown"}):
                continue
            try:
                ts = datetime.fromisoformat(submission_time(turn).replace("Z", "+00:00"))
            except (TypeError, ValueError, AttributeError):
                continue
            if ts.tzinfo is None:
                continue
            yield ts, scope, key, i, turn


def index_repeated_inputs(sessions: list[dict]) -> dict[tuple[str, str, int], PriorInputMatch]:
    """Index owned turns once per snapshot, including sessions not selected for L2.

    A changed filename or text is not proof of a different task. Keep a single
    auditable lead per turn, never text, paths or a calculated capability score.
    """
    previous = {}
    matches = {}
    timeline = sorted(_submissions(sessions), key=lambda row: row[:4])
    for _, concurrent in groupby(timeline, key=lambda row: row[0]):
        pending = {}
        for _, scope, key, i, turn in concurrent:
            for label, digest, material in _fingerprints(turn):
                category = "attachments" if label.startswith("全文") else "line"
                signature = (scope, category, digest)
                event = turn.get("event_id")
                prior = previous.get(signature)
                if prior:
                    prior_key, turn_no, prior_event, prior_material = prior
                    if (prior_key != key and (not event or event != prior_event)
                            and material != prior_material):
                        matches.setdefault((*key, i), PriorInputMatch(prior_key, turn_no, label))
                pending[signature] = (key, i, event, material)
        previous.update(pending)  # No match may use another submission at the same instant.
    return matches


# Used only to balance the L2 draw, never to create or grade an opportunity.
# Include underspecified handoffs as well as explicit references to completed work.
_RESUME = re.compile(
    r"^(?:请\s*)?(?:(?:继续|接着|接|接上|沿用|延续|接手|接续)(?:上次|昨天|上个|之前|上一|前一|上回)|"
    r"(?:上次|昨天|上回|上一场|上个会话).{0,36}(?:接着|继续|没弄完|没做完|接手)|"
    r"(?:please\s+)?(?:continue|resume|pick up|take over)\s+(?:from\s+)?"
    r"(?:(?:the\s+|our\s+)?(?:last|earlier|prior|previous|unfinished)\b|where we left off\b))", re.I,
)


def _explicit_method(turn, session):
    native = turn.get("user_skill_invocations") or []
    if any(isinstance(item, str) and item.strip() for item in native):
        return True
    safe_turn = {**turn, "user_skill_invocations": [item for item in native if isinstance(item, dict)]}
    declared, slash = declared_skills(safe_turn)
    if declared or slash:
        return True
    for key, kind in _requests(safe_turn, session, session.get("source_home")).items():
        if kind in METHOD_ASSETS:
            return True
        if key[0] == "file" and ("templates" in PurePosixPath(key[-1]).parts or persistent_script(key[-1])):
            return True
    return False


def d5_cue_keys(sessions, raw_telemetry, repeated_inputs) -> set[str]:
    """Group by pre-judgment clues only. Text, paths and identities stay local."""
    m5 = (raw_telemetry or {}).get("M5") or {}
    prior = (m5.get("cross_session_handoff_ratio") or {}).get("by_session") or {}
    marked = set()
    for s in sessions:
        if (s.get("is_system_noise") or s.get("headless_exec") or s.get("text_observed") is False
                or s.get("ownership_status") in {"unknown", "unverified", "unassigned"}):
            continue
        client, sid = s["client"], s["session_id"]
        turns = s.get("turns") or []
        forced = (s.get("forced_rate_limit_resume") or s.get("is_rate_limit_continuation")
                  or any(FORCED.search(t.get("user_text") or "") for t in turns[:2]))
        for i, t in enumerate(turns, 1):
            if (t.get("possible_text_sources") or t.get("delegated_predecessor") or t.get("auto_injected")
                    or t.get("actor", "human") not in {"human", "user"} or t.get("text_observed") is False
                    or t.get("user_text_status") in {"metadata_only", "source_truncated", "unknown"}):
                continue
            handoff = i <= 2 and not forced and (
                f"{client}/{sid}" in prior or
                any(_RESUME.match(line) for _, line in indexed_unquoted_lines(t.get("user_text") or "")))
            if handoff or (client, sid, i) in repeated_inputs or _explicit_method(t, s):
                marked.add(f"{client}:{sid}")
                break
    return marked
