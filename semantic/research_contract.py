"""Validation shared with the official research receiver through a public schema."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from pipeline.redaction import redact_text

from .schemas import DIMENSIONS
from .scoring import (
    CAPTURE_DEGRADED_GAP_RATIO,
    DIM_MIN_NEFF,
    EXECUTION_DEGRADED_GAP_RATIO,
    GLOBAL_GRADUATION_N,
    dimension_estimate,
    kish_effective_n,
)

RESEARCH_SCHEMA_VERSION = "3.0"
CONSENT_VERSION = "research-v1"
RESEARCH_MAX_BYTES = 256 * 1024

_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "docs" / "research-submission.schema.json"
_SCHEMA = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
_STDLIB_SCHEMA_KEYS = frozenset({
    "$schema", "$ref", "title", "description", "definitions", "type",
    "properties", "required", "additionalProperties", "enum", "minimum",
    "maximum", "pattern", "minLength", "maxLength", "maxItems", "uniqueItems", "items",
})
_HOST_LABELS = frozenset(_SCHEMA["definitions"]["publicHost"]["enum"])
_MODEL_LABEL = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_MODEL_EFFORT = re.compile(r":effort=(none|minimal|low|medium|high|xhigh|max|ultra)$")
_MODEL_BACKEND = re.compile(r"^(?:codex_cli|claude_cli|openai_http|anthropic_http):")
_MODEL_PROVIDER = re.compile(r"^(?:openai|anthropic|google|deepseek|moonshotai|alibaba|qwen)/")
_MODEL_UUID = re.compile(r"[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}")
_OPAQUE_ID = re.compile(r"[a-f0-9]{32,64}")
_TIERS = ("strong", "basic", "fail")
_BEHAVIOR_COUNTS = (
    "actor_attribution_counts", "episode_stage_counts", "event_type_counts", "event_arc_counts",
)


def normalize_public_model(raw: Any) -> tuple[str | None, str | None]:
    """Remove known provider wrappers and collapse identifiers that may contain private data."""
    if not isinstance(raw, str) or not raw.strip():
        return None, None
    original = raw.strip()
    label = original.lower()
    suffix = _MODEL_EFFORT.search(label)
    effort = suffix[1] if suffix else None
    if suffix:
        label = label[:suffix.start()]
    label = _MODEL_PROVIDER.sub("", _MODEL_BACKEND.sub("", label))
    if label in ("", "unknown"):
        return None, effort
    if label in ("未能归属到具体模型", "unattributed"):
        return "unattributed", None
    if (
        not _MODEL_LABEL.fullmatch(label)
        or _MODEL_UUID.search(label)
        or _OPAQUE_ID.fullmatch(label)
        or redact_text(original) != original
        or redact_text(label) != label
    ):
        return "other", effort
    return label, effort


def public_label(value: Any, kind: str) -> str | None:
    """Publish a supported harness or a normalized model identifier."""
    if kind == "model":
        return normalize_public_model(value)[0]
    if not isinstance(value, str) or not value.strip() or value.strip().lower() == "unknown":
        return None
    label = value.strip().lower()
    return label if label in _HOST_LABELS else "other"


def _validate_node(value: Any, schema: dict, path: str) -> None:
    """Validate the small, explicit draft-07 subset used by our pinned schema."""
    if set(schema) - _STDLIB_SCHEMA_KEYS:
        raise RuntimeError("Unsupported keyword in research submission schema")
    reference = schema.get("$ref")
    if reference:
        _validate_node(value, _SCHEMA["definitions"][reference.removeprefix("#/definitions/")], path)
        return
    kind = {
        type(None): "null", bool: "boolean", int: "integer", float: "number",
        str: "string", list: "array", dict: "object",
    }.get(type(value))
    if kind == "number" and value.is_integer():
        kind = "integer"
    expected = schema.get("type")
    if expected is not None:
        allowed = [expected] if isinstance(expected, str) else expected
        if kind not in allowed and not (kind == "integer" and "number" in allowed):
            raise ValueError(f"Invalid value type at {path}")
    if "enum" in schema and not any(
        value == item and (type(value) is type(item) or (kind in {"integer", "number"} and type(item) in (int, float)))
        for item in schema["enum"]
    ):
        raise ValueError(f"Unsupported value at {path}")
    if kind in {"integer", "number"}:
        if kind == "number" and not math.isfinite(value):
            raise ValueError(f"Non-finite number at {path}")
        if value < schema.get("minimum", -math.inf) or value > schema.get("maximum", math.inf):
            raise ValueError(f"Number outside range at {path}")
    elif kind == "string":
        if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", math.inf):
            raise ValueError(f"Invalid string length at {path}")
        if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
            raise ValueError(f"Invalid string format at {path}")
    elif kind == "object":
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False and set(value) - properties.keys():
            raise ValueError(f"Undeclared field at {path}")
        if set(schema.get("required", ())) - value.keys():
            raise ValueError(f"Missing required field at {path}")
        for key, child in properties.items():
            if key in value:
                _validate_node(value[key], child, f"{path}.{key}")
    elif kind == "array":
        if len(value) > schema.get("maxItems", math.inf):
            raise ValueError(f"Too many entries at {path}")
        for item in value:
            _validate_node(item, schema["items"], f"{path}[]")
        if schema.get("uniqueItems") and any(item in value[:i] for i, item in enumerate(value)):
            raise ValueError(f"Duplicate entry at {path}")


def _ordered(values: tuple[int | None, ...], label: str) -> None:
    known = [value for value in values if value is not None]
    if known != sorted(known):
        raise ValueError(f"Inconsistent counts at {label}")


def _check_estimate(check: dict, path: str) -> tuple[int, tuple[float, float] | None]:
    pairs = [(check[tier], check[f"weighted_{tier}"]) for tier in _TIERS]
    n = sum(count for count, _ in pairs)
    q = check["weight_sq_sum"]
    if n == 0 and q is None and all(weight is None for _, weight in pairs):
        return n, None
    if any(weight is None or (count == 0) != (weight == 0) for count, weight in pairs):
        raise ValueError(f"Inconsistent weighted counts at {path}")
    strong, basic, fail = (float(weight) for _, weight in pairs)
    w = strong + basic + fail
    if n == 0:
        if w != 0 or q != 0:
            raise ValueError(f"Inconsistent weight moments at {path}.weight_sq_sum")
        return n, None
    if q is None or w < n - 1e-6 or not w * w / n - 1e-4 <= q <= w * w + 1e-4:
        raise ValueError(f"Inconsistent weight moments at {path}.weight_sq_sum")
    return n, (kish_effective_n(w, q), (strong + 0.5 * basic) / w)


def _weighted_counts(raw: dict, weighted: dict, path: str) -> None:
    if raw.keys() != weighted.keys():
        raise ValueError(f"Inconsistent weighted count keys at {path}")
    for key, count in raw.items():
        weight = weighted[key]
        child = f"{path}.{key}"
        if isinstance(count, dict):
            _weighted_counts(count, weight, child)
        elif weight is None or (count == 0) != (weight == 0) or weight < count - 1e-6:
            raise ValueError(f"Inconsistent weighted counts at {child}")


def _match_number(value: float | None, expected: float | None, tolerance: float, path: str) -> None:
    if expected is None:
        consistent = value is None
    else:
        consistent = value is not None and abs(value - expected) <= tolerance
    if not consistent:
        raise ValueError(f"Inconsistent value at {path}")


def _checked_ratio(numerator: int | None, denominator: int | None, reported: float | None, path: str) -> float:
    if numerator is None or denominator is None:
        return reported if reported is not None else 0.0
    _ordered((numerator, denominator), path)
    calculated = numerator / denominator if denominator else 0.0
    if reported is not None:
        _match_number(reported, calculated, 1e-9, path)
    return calculated


def _execution_count(execution: dict, key: str, sampled_count: int | None) -> int | None:
    count = execution.get(key)
    if count is None:
        return sampled_count
    if sampled_count is not None and count != sampled_count:
        raise ValueError(f"Inconsistent value at coverage.execution.{key}")
    return count


def _coverage_gates(coverage: dict, sampling_design_version: int | None) -> tuple[bool, bool]:
    snapshot = coverage["full_snapshot_gap_stats"]
    evidence_ratio = coverage["evidence_gap_ratio"]
    if snapshot is not None:
        gap_ratio = _checked_ratio(snapshot["gap_turns"], snapshot["total_turns"], evidence_ratio,
                                   "coverage.full_snapshot_gap_stats")
    else:
        gap_ratio = _checked_ratio(coverage["unscorable_evidence_gap_turns"], coverage["total_turns"],
                                   evidence_ratio, "coverage.evidence_gap_ratio")

    sampling = coverage["sampling"]
    _ordered(tuple(sampling[name] for name in
                   ("completed_sessions", "sampled_sessions", "total_scorable_sessions")), "L2 sampling")
    episodes = sampling["episodes"]
    unit = episodes.get("unit")
    if unit is None and (sampling_design_version == 4 or "limit" in episodes):
        raise ValueError("Missing required field at coverage.sampling.episodes.unit")
    if unit == "decision_point" and sampling_design_version != 4:
        raise ValueError("Decision points require sampling design v4 at coverage.sampling.episodes.unit")
    _ordered(tuple(episodes[name] for name in
                   ("completed_episodes", "selected_episodes", "eligible_episodes")), "L3 sampling")
    _ordered((episodes["selected_episodes"], episodes.get("limit")), "coverage.sampling.episodes.limit")

    execution = coverage["execution"]
    failure_ratios = []
    for sampled, finished, expected_key, completed_key, failed_key, ratio_key in (
        (sampling["sampled_sessions"], sampling["completed_sessions"],
         "l2_requested_sessions", "l2_completed_sessions", "l2_failed_sessions", "l2_failure_ratio"),
        (episodes["selected_episodes"], episodes["completed_episodes"],
         "l3_selected_episodes", "l3_completed_episodes", "l3_failed_episodes", "l3_execution_gap_ratio"),
    ):
        expected = _execution_count(execution, expected_key, sampled)
        completed = _execution_count(execution, completed_key, finished)
        failed = execution.get(failed_key)
        path = f"coverage.execution.{ratio_key}"
        _ordered((completed, expected), path)
        if expected is not None and completed is not None:
            inferred_failed = expected - completed
            if failed is not None and failed != inferred_failed:
                raise ValueError(f"Inconsistent execution counts at {path}")
            failed = inferred_failed
        failure_ratios.append(_checked_ratio(failed, expected, execution.get(ratio_key), path))
    capture_degraded = gap_ratio > CAPTURE_DEGRADED_GAP_RATIO
    execution_degraded = max(failure_ratios) > EXECUTION_DEGRADED_GAP_RATIO
    if coverage["capture_degraded"] != capture_degraded:
        raise ValueError("Inconsistent value at coverage.capture_degraded")
    if coverage["execution_degraded"] != execution_degraded:
        raise ValueError("Inconsistent value at coverage.execution_degraded")
    return capture_degraded, execution_degraded


def validate_research_submission(payload: Any) -> None:
    """Reproduce scoring from the transported moments, with content-free errors."""
    _validate_node(payload, _SCHEMA, "submission")
    profile = payload["capability_profile"]
    for group in _BEHAVIOR_COUNTS:
        weighted = f"weighted_{group}"
        _weighted_counts(profile[group], profile[weighted], weighted)
    for event, count in profile["event_arc_counts"].items():
        if count > profile["event_type_counts"][event]:
            raise ValueError(f"Inconsistent event and arc counts at event_arc_counts.{event}")

    sampling_design_version = payload["submission_meta"]["bench_versions"].get("sampling_design_version")
    capture_degraded, execution_degraded = _coverage_gates(profile["coverage"], sampling_design_version)
    checks = profile["checks"]
    credits = []
    blind_spots = []
    reliable_count = 0
    n_total = 0
    for dimension, meta in DIMENSIONS.items():
        estimates = []
        for code in meta["checks"]:
            n, estimate = _check_estimate(checks[code], f"checks.{code}")
            n_total += n
            if estimate is not None:
                estimates.append(estimate)
        neff, score = dimension_estimate(estimates)
        observed = profile["dimensions"][dimension]
        path = f"dimensions.{dimension}"
        _match_number(observed["effective_n"], neff, 1e-3, f"{path}.effective_n")
        blind = observed["source_blind_spot"]
        reliable = not blind and neff >= DIM_MIN_NEFF
        reliable_count += reliable
        _match_number(observed["raw_score_pct"], score * 100 if reliable else None, 0.02, f"{path}.raw_score_pct")
        credit = None
        if blind:
            blind_spots.append(dimension)
        else:
            credit = 0.0 if score is None else score * min(1.0, neff / DIM_MIN_NEFF)
            credits.append(credit)
        _match_number(observed["credit_score_pct"], credit * 100 if credit is not None else None,
                      0.02, f"{path}.credit_score_pct")

    composite = profile["composite"]
    final_score = None
    if capture_degraded:
        status = "capture_degraded_unscored"
    elif execution_degraded:
        status = "execution_degraded_unscored"
    elif n_total == 0 or not credits:
        status = "no_valid_checks"
    else:
        status = ("graduated" if reliable_count == len(DIMENSIONS) and n_total >= GLOBAL_GRADUATION_N
                  else "provisional_partial_coverage")
        final_score = sum(credits) / len(credits) * 100
    if composite["graduation_status"] != status:
        raise ValueError("Inconsistent value at composite.graduation_status")
    if composite["reliable_dimensions_count"] != reliable_count:
        raise ValueError("Inconsistent value at composite.reliable_dimensions_count")
    if sorted(composite["blind_spot_dimensions"]) != blind_spots:
        raise ValueError("Inconsistent value at composite.blind_spot_dimensions")
    _match_number(composite["final_score_pct"], final_score, 0.02, "composite.final_score_pct")
