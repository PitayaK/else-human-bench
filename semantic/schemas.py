"""Canonical schemas, taxonomy metadata, and deterministic validators for L2 & L3."""
from __future__ import annotations

from copy import deepcopy
import re

STAGES = ("S0", "S1", "S2", "S3", "S4")

EVENT_TYPES = (
    "framing_request",
    "constrained_change",
    "unverified_claim_or_tradeoff",
    "external_fault_report",
    "agent_drift_or_stall",
    "delivery_or_release_gate",
    "revision_feedback",
    "decision_fork",
    "method_reuse_opportunity",
    "cross_session_handoff",
)

DIMENSIONS = {
    "D1": {
        "name": "意图与上下文锚定",
        "en_name": "Framing & Anchoring",
        "passive": False,
        "checks": ("D1-C1", "D1-C2", "D1-C3"),
    },
    "D2": {
        "name": "批判追问与排错纠偏",
        "en_name": "Critical Steering & Troubleshooting",
        "passive": True,
        "checks": ("D2-C1", "D2-C2", "D2-C3"),
    },
    "D3": {
        "name": "交付核验与边界把关",
        "en_name": "Verification & Edge-Case Rigor",
        "passive": False,
        "checks": ("D3-C1", "D3-C2", "D3-C3"),
    },
    "D4": {
        "name": "决策主权与有条件授权",
        "en_name": "Decision Sovereignty & Calibrated Delegation",
        "passive": False,
        "checks": ("D4-C1",),
    },
    "D5": {
        "name": "跨会话沉淀与复用",
        "en_name": "Cross-Session Codification & Reuse",
        "passive": False,
        "checks": ("D5-C1", "D5-C2"),
    },
}

CHECKS = {
    "D1-C1": {"dimension": "D1", "name": "目标与完成态清晰", "event_type": "framing_request", "conditional": False},
    "D1-C2": {"dimension": "D1", "name": "必要前提与最小上下文", "event_type": "framing_request", "conditional": True},
    "D1-C3": {"dimension": "D1", "name": "红线与边界前置", "event_type": "constrained_change", "conditional": False},
    "D2-C1": {"dimension": "D2", "name": "用户提出批判追问时的质量", "event_type": "unverified_claim_or_tradeoff", "conditional": False},
    "D2-C2": {"dimension": "D2", "name": "故障现场与期望差清晰", "event_type": "external_fault_report", "conditional": False},
    "D2-C3": {"dimension": "D2", "name": "跑偏纠偏与消减不确定性", "event_type": "agent_drift_or_stall", "conditional": False},
    "D3-C1": {"dimension": "D3", "name": "交付与放行核验", "event_type": "delivery_or_release_gate", "conditional": False},
    "D3-C2": {"dimension": "D3", "name": "用户提出修改反馈时的质量", "event_type": "revision_feedback", "conditional": False},
    "D3-C3": {"dimension": "D3", "name": "边界与连带影响把关", "event_type": "delivery_or_release_gate", "conditional": True},
    "D4-C1": {"dimension": "D4", "name": "关键取舍与有条件放权", "event_type": "decision_fork", "conditional": False},
    "D5-C1": {"dimension": "D5", "name": "方法沉淀、复用与迭代", "event_type": "method_reuse_opportunity", "conditional": False},
    "D5-C2": {"dimension": "D5", "name": "跨会话有效接续", "event_type": "cross_session_handoff", "conditional": False},
}

EVENT_TO_CHECKS: dict[str, tuple[str, ...]] = {}
for _cid, _meta in CHECKS.items():
    EVENT_TO_CHECKS.setdefault(_meta["event_type"], ())
    EVENT_TO_CHECKS[_meta["event_type"]] = (*EVENT_TO_CHECKS[_meta["event_type"]], _cid)

ACTOR_ATTRIBUTIONS = (
    "human_authored",
    "human_selected_ai_proposal",
    "human_conditional_delegation",
    "upstream_agent_prompt_excluded",
    "model_only_uncredited",
)

# Three-tier scoring verdicts + explicit non-denominator exclusions.
SCORED_VERDICTS = ("STRONG", "BASIC", "FAIL")
VERDICT_POINTS = {"STRONG": 1.0, "BASIC": 0.5, "FAIL": 0.0}
ALL_VERDICTS = ("STRONG", "BASIC", "FAIL", "EXCLUDED_MODEL_ONLY", "NO_OPPORTUNITY")
EXCLUDED_ATTRIBUTIONS = {"model_only_uncredited", "upstream_agent_prompt_excluded"}

# Strict JSON Schemas compatible with OpenAI/Codex --output-schema and Claude --json-schema.
L2_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "episodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "u_start": {"type": "integer"},
                    "u_end": {"type": "integer"},
                    "stage": {"type": "string", "enum": list(STAGES)},
                    "is_sim": {"type": "boolean"},
                    "goal_summary": {"type": "string"},
                    "events": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "event_type": {"type": "string", "enum": list(EVENT_TYPES)},
                                "turn_indices": {"type": "array", "items": {"type": "integer"}},
                                "target": {"type": "string"},
                                "evidence_note": {"type": "string"},
                            },
                            "required": ["event_type", "turn_indices", "target", "evidence_note"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["u_start", "u_end", "stage", "is_sim", "goal_summary", "events"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["episodes"],
    "additionalProperties": False,
}

L3_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "checks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "check_id": {"type": "string", "enum": list(CHECKS.keys())},
                    "event_type": {"type": "string", "enum": list(EVENT_TYPES)},
                    "verdict": {"type": "string", "enum": list(ALL_VERDICTS)},
                    "target": {"type": "string"},
                    "actor_attribution": {"type": "string", "enum": list(ACTOR_ATTRIBUTIONS)},
                    "evidence_turns": {"type": "array", "items": {"type": "integer"}},
                    "reason": {"type": "string"},
                },
                "required": [
                    "candidate_id",
                    "check_id",
                    "event_type",
                    "verdict",
                    "target",
                    "actor_attribution",
                    "evidence_turns",
                    "reason",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["checks"],
    "additionalProperties": False,
}

_L3_CANDIDATE_FIELDS = ("check_id", "event_type", "target")
L3_WIRE_RESPONSE_SCHEMA = deepcopy(L3_RESPONSE_SCHEMA)
_wire_check = L3_WIRE_RESPONSE_SCHEMA["properties"]["checks"]["items"]
for _field in _L3_CANDIDATE_FIELDS:
    del _wire_check["properties"][_field]
    _wire_check["required"].remove(_field)

L2_BATCH_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "sessions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "session_key": {"type": "string"},
                    "episodes": L2_RESPONSE_SCHEMA["properties"]["episodes"],
                },
                "required": ["session_key", "episodes"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["sessions"],
    "additionalProperties": False,
}

L3_BATCH_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "episodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ep_uid": {"type": "string"},
                    "checks": L3_RESPONSE_SCHEMA["properties"]["checks"],
                },
                "required": ["ep_uid", "checks"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["episodes"],
    "additionalProperties": False,
}


def normalize_target(value: str) -> str:
    """Normalize an event/check target slug for incident-level deduplication."""
    raw = (value or "").strip().casefold()
    raw = re.sub(r"[\s_/\\:.-]+", "-", raw)
    return raw.strip("-") or "default"


def event_identity(event_type: str, target: str, turns: list[int]) -> tuple[str, str, int | None]:
    """A separate release of the same object has its own decision boundary."""
    cutoff = max(turns) if event_type == "delivery_or_release_gate" and turns else None
    return event_type, normalize_target(target), cutoff


def validate_l2_window(
    payload: dict,
    expected_indices: list[int],
) -> list[str]:
    """Validate an LLM L2 response over a contiguous sorted list of turn_indices."""
    errors: list[str] = []
    if not isinstance(payload, dict) or not isinstance(payload.get("episodes"), list):
        return ["Top-level object must contain an 'episodes' list."]
    if not expected_indices:
        return [] if not payload["episodes"] else ["Expected empty episodes for empty input."]
    episodes = payload["episodes"]
    if not episodes:
        return [f"Expected episodes covering turns {expected_indices[0]}..{expected_indices[-1]}, got empty list."]

    expected_set = set(expected_indices)
    covered: list[int] = []
    prev_end = None

    for idx, ep in enumerate(episodes):
        if not isinstance(ep, dict):
            errors.append(f"Episode #{idx} is not an object.")
            continue
        u_start, u_end = ep.get("u_start"), ep.get("u_end")
        stage = ep.get("stage")
        is_sim = ep.get("is_sim")
        if type(u_start) is not int or type(u_end) is not int:
            errors.append(f"Episode #{idx} u_start/u_end must be integers.")
            continue
        if u_start > u_end:
            errors.append(f"Episode #{idx} has u_start={u_start} > u_end={u_end}.")
            continue
        if prev_end is not None and u_start <= prev_end:
            errors.append(f"Episode #{idx} overlaps previous episode (u_start={u_start} <= prev_end={prev_end}).")
        prev_end = u_end
        span = [t for t in expected_indices if u_start <= t <= u_end]
        if not span or span[0] != u_start or span[-1] != u_end:
            errors.append(f"Episode #{idx} span [{u_start}, {u_end}] does not align to expected turn indices.")
        covered.extend(span)

        if stage not in STAGES:
            errors.append(f"Episode #{idx} has invalid stage {stage!r}.")
        if not isinstance(is_sim, bool):
            errors.append(f"Episode #{idx} is_sim must be boolean.")
        if is_sim and stage != "S0":
            errors.append(f"Episode #{idx} sets is_sim=true but stage={stage!r} (must be S0).")

        events = ep.get("events")
        if not isinstance(events, list):
            errors.append(f"Episode #{idx} events must be a list.")
            continue
        if stage == "S0" and events:
            errors.append(f"Episode #{idx} is S0 and must not emit L3 events (got {len(events)}).")
        span_set = set(span)
        for ev_i, ev in enumerate(events):
            if not isinstance(ev, dict):
                errors.append(f"Episode #{idx} event #{ev_i} is not an object.")
                continue
            et = ev.get("event_type")
            if et not in EVENT_TYPES:
                errors.append(f"Episode #{idx} event #{ev_i} has unknown event_type {et!r}.")
            t_indices = ev.get("turn_indices")
            if not isinstance(t_indices, list) or not t_indices or not all(type(x) is int for x in t_indices):
                errors.append(f"Episode #{idx} event #{ev_i} turn_indices must be a non-empty list of ints.")
            else:
                out_of_range = [x for x in t_indices if x not in expected_set]
                if out_of_range:
                    errors.append(f"Episode #{idx} event #{ev_i} has out-of-window turn_indices {out_of_range}.")
                elif max(t_indices) not in span_set:
                    errors.append(
                        f"Episode #{idx} event #{ev_i} has its decision cutoff outside episode span [{u_start}, {u_end}]."
                    )
                elif et == "cross_session_handoff" and max(t_indices) > 2:
                    errors.append(f"Episode #{idx} event #{ev_i} cross_session_handoff is limited to turns 1 and 2.")
                elif et == "external_fault_report" and len(t_indices) != 1:
                    errors.append(
                        f"Episode #{idx} event #{ev_i} external_fault_report must cite only the first actual "
                        "fault report or troubleshooting request, excluding announcements and follow-ups."
                    )
            if not isinstance(ev.get("target"), str) or not ev["target"].strip():
                errors.append(f"Episode #{idx} event #{ev_i} must have a non-empty target.")
            if not isinstance(ev.get("evidence_note", ""), str):
                errors.append(f"Episode #{idx} event #{ev_i} evidence_note must be a string.")
        if not isinstance(ep.get("goal_summary", ""), str):
            errors.append(f"Episode #{idx} goal_summary must be a string.")

    if covered != expected_indices:
        missing = sorted(expected_set - set(covered))
        extra = sorted(set(covered) - expected_set)
        errors.append(
            f"Coverage mismatch: expected {expected_indices[0]}..{expected_indices[-1]} "
            f"(missing={missing[:10]}, extra={extra[:10]})."
        )
    return errors


def validate_l2_session(episodes: list[dict], total_turns: int) -> list[str]:
    """Final full-session structural assertion over 1..total_turns (including gaps)."""
    errors: list[str] = []
    if total_turns == 0:
        return [] if not episodes else ["Session has 0 turns but produced episodes."]
    covered: list[int] = []
    prev_end = 0
    for idx, ep in enumerate(episodes):
        u_start, u_end = ep.get("u_start"), ep.get("u_end")
        status = ep.get("evidence_status")
        stage = ep.get("stage")
        if type(u_start) is not int or type(u_end) is not int or u_start > u_end:
            errors.append(f"Episode #{idx} invalid bounds [{u_start}, {u_end}].")
            continue
        if u_start != prev_end + 1:
            errors.append(f"Episode #{idx} gap/overlap: expected u_start={prev_end + 1}, got {u_start}.")
        prev_end = u_end
        covered.extend(range(u_start, u_end + 1))
        if status == "unscorable_evidence_gap":
            if stage is not None:
                errors.append(f"Episode #{idx} unscorable_evidence_gap must have stage=None, got {stage!r}.")
            if ep.get("events"):
                errors.append(f"Episode #{idx} unscorable_evidence_gap must have no events.")
        elif status == "unscorable_input_limit":
            audit = ep.get("input_limit") or {}
            if (u_start != u_end or stage is not None or ep.get("events")
                    or type(audit.get("request_chars")) is not int or type(audit.get("max_chars")) is not int
                    or not (0 < audit["max_chars"] < audit["request_chars"])):
                errors.append(f"Episode #{idx} invalid program-detected input limit.")
        elif status == "scorable":
            if stage not in STAGES:
                errors.append(f"Episode #{idx} scorable episode has invalid stage {stage!r}.")
        else:
            errors.append(f"Episode #{idx} has invalid evidence_status {status!r}.")
    if covered != list(range(1, total_turns + 1)):
        errors.append(f"Session coverage mismatch: covered {len(covered)} turns vs expected {total_turns}.")
    return errors


def hydrate_l3_response(payload: dict, allowed_candidates: list[dict]) -> dict:
    """Fill omitted fields from this item's manifest while preserving supplied values for validation."""
    hydrated = deepcopy(payload)
    if not isinstance(hydrated, dict) or not isinstance(hydrated.get("checks"), list):
        return hydrated
    expected = {
        candidate["candidate_id"]: candidate for candidate in allowed_candidates
        if isinstance(candidate.get("candidate_id"), str) and candidate["candidate_id"]
    }
    for row in hydrated["checks"]:
        if not isinstance(row, dict):
            continue
        candidate_id = row.get("candidate_id")
        if isinstance(candidate_id, str) and candidate_id in expected:
            for field in _L3_CANDIDATE_FIELDS:
                row.setdefault(field, expected[candidate_id][field])
    return hydrated


def validate_l3_output(
    payload: dict,
    allowed_candidates: list[dict],
    valid_turn_indices: set[int] | dict[str, set[int]],
) -> list[str]:
    """Validate a bijection from all candidates (including conditional ones) to verdicts."""
    errors: list[str] = []
    if not isinstance(payload, dict) or set(payload) != {"checks"} or not isinstance(payload["checks"], list):
        return ["Expected exactly one top-level checks array."]
    if any(not isinstance(c.get("candidate_id"), str) or not c["candidate_id"] for c in allowed_candidates):
        return ["Candidate manifest lacks a stable candidate_id; regenerate the candidate list."]
    expected = {c["candidate_id"]: c for c in allowed_candidates}
    if len(expected) != len(allowed_candidates):
        return ["Candidate manifest contains repeated IDs."]
    seen: set[str] = set()

    for idx, item in enumerate(payload["checks"]):
        if not isinstance(item, dict):
            errors.append(f"Check #{idx} is not an object.")
            continue
        expected_fields = L3_RESPONSE_SCHEMA["properties"]["checks"]["items"]["properties"]
        if set(item) != expected_fields.keys():
            errors.append(f"Check #{idx} has extra or missing fields.")
        verdict = item.get("verdict")
        attr = item.get("actor_attribution")
        turns = item.get("evidence_turns")

        candidate_id = item.get("candidate_id")
        if not isinstance(candidate_id, str) or candidate_id not in expected:
            errors.append(f"Check #{idx} has an unknown or missing candidate_id.")
            continue
        if candidate_id in seen:
            errors.append(f"Duplicate candidate_id {candidate_id}.")
        seen.add(candidate_id)
        candidate = expected[candidate_id]
        for field in ("check_id", "event_type", "target"):
            if item.get(field) != candidate[field]:
                errors.append(f"Candidate {candidate_id} must echo {field} exactly.")
        # Use the trusted key for all subsequent rubric and attribution checks.
        cid = candidate["check_id"]
        if verdict not in ALL_VERDICTS:
            errors.append(f"Check #{idx} invalid verdict {verdict!r}.")
        elif verdict == "NO_OPPORTUNITY" and not CHECKS[cid]["conditional"]:
            errors.append(
                f"Check #{idx} {cid} is non-conditional once its event was triggered; verdict must be STRONG, BASIC, FAIL, or EXCLUDED_MODEL_ONLY (no pseudo-N/A)."
            )
        if attr not in ACTOR_ATTRIBUTIONS:
            errors.append(f"Check #{idx} invalid actor_attribution {attr!r}.")
        elif verdict in SCORED_VERDICTS and attr in EXCLUDED_ATTRIBUTIONS:
            errors.append(
                f"Check #{idx} sets actor_attribution={attr!r} (not human-attributed) but verdict={verdict!r}; must use EXCLUDED_MODEL_ONLY."
            )
        elif verdict == "EXCLUDED_MODEL_ONLY" and attr not in EXCLUDED_ATTRIBUTIONS:
            errors.append(f"Check #{idx} EXCLUDED_MODEL_ONLY cannot have a human actor_attribution.")
        allowed_turns = valid_turn_indices[candidate_id] if isinstance(valid_turn_indices, dict) else valid_turn_indices
        if not isinstance(turns, list) or (verdict in SCORED_VERDICTS and not turns):
            errors.append(f"Check #{idx} scored verdict ({verdict}) must cite non-empty evidence_turns.")
        elif any(type(t) is not int or t not in allowed_turns for t in turns):
            errors.append(f"Check #{idx} cites turn outside episode context: {turns}.")
        elif candidate.get("event_turn_indices") and any(t > max(candidate["event_turn_indices"]) for t in turns):
            errors.append(f"Check #{idx} cites turns after the human decision.")
        elif (cid in {"D2-C2", "D3-C2"} and verdict in SCORED_VERDICTS and candidate.get("event_turn_indices")
              and not set(turns).intersection(candidate["event_turn_indices"])):
            errors.append(f"Check #{idx} {cid} must cite at least one of this candidate's report or feedback turns.")
        if not isinstance(item.get("reason"), str) or not item["reason"].strip():
            errors.append(f"Check #{idx} must include a concise reason.")

    for missing in sorted(expected.keys() - seen):
        errors.append(f"Missing verdict for candidate_id {missing}.")
    return errors


def validate_finalized_checks(record: dict, candidates: list[dict], valid_turns: set[int] | dict[str, set[int]]) -> list[str]:
    """Reject corrupt, legacy or misrouted cached judgements before they can enter scoring."""
    if not isinstance(record, dict):
        return ["Expected a finalized episode judgement."]
    rows = []
    for bucket, verdicts in (("checks", SCORED_VERDICTS), ("not_triggered", ("NO_OPPORTUNITY",)),
                             ("excluded_model_only", ("EXCLUDED_MODEL_ONLY",))):
        items = record.get(bucket)
        if not isinstance(items, list) or any(not isinstance(item, dict) or item.get("verdict") not in verdicts for item in items):
            return [f"Invalid finalized judgement bucket {bucket}."]
        rows.extend(items)
    return validate_l3_output({"checks": rows}, candidates, valid_turns)


def validate_l2_batch(
    payload: dict,
    expected_by_key: dict[str, list[int]],
) -> list[str]:
    """Validate a multi-session batched L2 response cleanly against every session's turn span."""
    errors: list[str] = []
    if not isinstance(payload, dict) or not isinstance(payload.get("sessions"), list):
        return ["Top-level batch object must contain a 'sessions' list."]
    seen: set[str] = set()
    for idx, item in enumerate(payload["sessions"]):
        if not isinstance(item, dict):
            errors.append(f"Batch item #{idx} is not an object.")
            continue
        key = item.get("session_key")
        if not isinstance(key, str) or key not in expected_by_key:
            errors.append(f"Batch item #{idx} has unexpected session_key {key!r}.")
            continue
        if key in seen:
            errors.append(f"Duplicate session_key {key!r} in L2 batch.")
            continue
        seen.add(key)
        sub_errs = validate_l2_window({"episodes": item.get("episodes")}, expected_by_key[key])
        for err in sub_errs:
            errors.append(f"[{key}] {err}")
    missing = sorted(set(expected_by_key) - seen)
    if missing:
        errors.append(f"Missing sessions in L2 batch output: {missing}")
    return errors


def validate_l3_batch(
    payload: dict,
    expected_by_ep_uid: dict[str, tuple[list[dict], set[int]]],
) -> list[str]:
    """Validate a multi-episode / multi-session batched L3 response against every episode's candidates."""
    errors: list[str] = []
    if not isinstance(payload, dict) or not isinstance(payload.get("episodes"), list):
        return ["Top-level batch object must contain an 'episodes' list."]
    seen: set[str] = set()
    for idx, item in enumerate(payload["episodes"]):
        if not isinstance(item, dict):
            errors.append(f"Batch item #{idx} is not an object.")
            continue
        ep_uid = item.get("ep_uid")
        if not isinstance(ep_uid, str) or ep_uid not in expected_by_ep_uid:
            errors.append(f"Batch item #{idx} has unexpected ep_uid {ep_uid!r}.")
            continue
        if ep_uid in seen:
            errors.append(f"Duplicate ep_uid {ep_uid!r} in L3 batch.")
            continue
        seen.add(ep_uid)
        cands, valid_turns = expected_by_ep_uid[ep_uid]
        sub_errs = validate_l3_output({"checks": item.get("checks")}, cands, valid_turns)
        for err in sub_errs:
            errors.append(f"[{ep_uid}] {err}")
    missing = sorted(set(expected_by_ep_uid) - seen)
    if missing:
        errors.append(f"Missing episodes in L3 batch output: {missing}")
    return errors
