"""Deterministic event-to-question routing shared by L2 export and L3 evaluation."""
from __future__ import annotations

import hashlib
import json
import re

from pipeline.redaction import redact_text

from .context_builder import SessionView
from .schemas import CHECKS, EVENT_TO_CHECKS, event_identity


def human_event_turns(view: SessionView, event: dict, start: int) -> list[int]:
    """Exclude upstream instructions without promoting older background to a new decision."""
    indices = list(event.get("turn_indices") or [])
    if event.get("event_type") not in ("framing_request", "constrained_change"):
        return indices
    human = [i for i in indices if not ((turn := view.turn_by_index(i)) and turn.possible_text_sources)]
    return human if human and max(human) >= start else []


def candidate_inventory(session_view: SessionView, episode: dict) -> tuple[list[dict], dict[str, int]]:
    """Deterministically map L2 `events[]` to candidate L3 checks, with upstream-prompt guardrails."""
    if episode.get("evidence_status") != "scorable" or episode.get("stage") == "S0":
        return [], {}
    excluded: dict[str, int] = {}
    candidates: list[dict] = []
    seen: set[tuple[str, str, int | None]] = set()
    for ev in episode.get("events") or []:
        et = ev.get("event_type")
        target = str(ev.get("target") or "default")
        ev_turns = human_event_turns(session_view, ev, episode.get("u_start", 1))
        if not ev_turns:
            continue
        _, normalized, cutoff = event_identity(et, target, ev_turns)
        for cid in EVENT_TO_CHECKS.get(et, ()):
            dedupe_key = (cid, normalized, cutoff)
            if dedupe_key in seen:
                continue
            if cid in {"D1-C1", "D1-C3"} and ev_turns and set(ev_turns) <= (session_view.project_openings | session_view.unverified_attachment_openings):
                # For pure native attachment submissions there are no observed words in which
                # a visible goal/boundary could be found. Free-form L2 descriptions
                # and later helper actions cannot establish this decision-time fact.
                rooted = [session_view.turn_by_index(ti) for ti in ev_turns]
                if not any(_observable_project_opening(t) for t in rooted if t is not None):
                    excluded[cid] = excluded.get(cid, 0) + 1
                    continue
            seen.add(dedupe_key)
            identity = [episode["ep_uid"], cid, et, target, sorted(set(ev_turns))]
            digest = hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
            candidates.append(
                {
                    "candidate_id": digest,
                    "check_id": cid,
                    "check_name": CHECKS[cid]["name"],
                    "event_type": et,
                    "conditional": CHECKS[cid]["conditional"],
                    "target": redact_text(target),
                    "event_turn_indices": ev_turns,
                    "evidence_note": redact_text(ev.get("evidence_note", "")),
                }
            )
    return candidates, excluded


# This narrow source-coverage test applies only to verified Project openings.
# Do not apply a language/length classifier to ordinary clients or later turns.
_SOURCE_TAG = re.compile(r"<(article|document|source|transcript|blockquote|原文|素材|正文)\b[^>]*>.*?(?:</\1\s*>|$)", re.I | re.S)
_FENCE = re.compile(r"(?ms)^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]*\1[ \t]*$|\Z)")
_QUOTED = re.compile(r'“[^”]*(?:”|$)|「[^」]*(?:」|$)|『[^』]*(?:』|$)|"[^"]*(?:"|$)|《[^》]*(?:》|$)')
_SOURCE_START = re.compile(r"^(?:原文|正文|材料|素材|源文|文章标题|标题|摘要|source|article|transcript|title|abstract)\s*[:：]", re.I)
_MATERIAL_LABEL = re.compile(
    r"^(?:以下(?:是|为)|下面(?:是|为)|这是|这是本次)?(?:附件|原文|速记|材料|稿件|正文|采访稿)(?:如下|见附件|供参考)?[。:：.！!]*$|"
    r"^(?:供参考|for reference|here is (?:the )?(?:source|article|document))[。:：.!！]*$", re.I
)
_TASK_START = re.compile(r"^(?:我的(?:要求|任务|问题|需求)|任务|指令|处理要求|输出要求|交付要求|硬约束|注意事项|task|request|instructions?|requirements?)\s*[:：]\s*\S", re.I)
_ADDRESSEE = re.compile(r"(?:^|[。！？.!?]\s*)(?:请|帮我|给我|你帮我|我(?:要你|需要你|希望你)|麻烦|"
                        r"不要|禁止|必须|务必|(?:can|could|would) you\b|please\b)", re.I)
# Structural forms of an outer request: disposing of an object (把/将), referring
# to the submitted material as an operand, or specifying a requested deliverable.
# Without a cue, an isolated sentence or bare title is still ambiguous in a Project.
_TASK_FORM = re.compile(r"^(?:把|将(?!来|于|会))\S|"
                        r"^[^\s，。；！？,.!?;：:]{1,6}(?:附件(?:里|中|的)|这份|这篇|这段|上文|下文)|"
                        r"^(?:给|来|找|选)(?:一[份版张幅个]|个|张|幅)|"
                        r"^(?:直接|立即|现在)\S")


def _observable_project_opening(turn):
    if turn.answer_parts or turn.user_skill_invocations:
        return True
    # Keep paragraph/section boundaries. An apparent request in a quote or raw
    # source section cannot establish that the human addressed it to the agent.
    text = _QUOTED.sub("", _SOURCE_TAG.sub("\n", _FENCE.sub("\n", turn.user_text)))
    outer = []
    in_source = source_has_content = blank = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            blank = True
            continue
        new_paragraph, blank = blank, False
        if line.startswith(">"):
            continue
        heading = re.match(r"^#{1,6}\s+", line)
        stripped = line[heading.end():].strip() if heading else line
        if _TASK_START.match(stripped) and (not in_source or (source_has_content and (new_paragraph or heading))):
            return True
        start = _SOURCE_START.match(stripped)
        if start:
            in_source = True
            source_has_content = bool(stripped[start.end():].strip())
        elif in_source:
            source_has_content = True
        elif not heading and not _MATERIAL_LABEL.fullmatch(stripped):
            outer.append(stripped)
    if not outer:
        return False
    # Do not search arbitrary passages of a pasted body for task vocabulary.
    # A separate caption is observable text, but a purely factual caption still
    # cannot establish a directive by its length, punctuation or file attachment.
    return any(_ADDRESSEE.search(line) or _TASK_FORM.match(line) for line in (outer[0], outer[-1]))


def build_candidate_checks(session_view: SessionView, episode: dict) -> list[dict]:
    return candidate_inventory(session_view, episode)[0]
