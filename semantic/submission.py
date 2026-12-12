"""Privacy-audited research submissions, with local support for legacy v2 files.

Design redlines:
1. ZERO optional human self-report fields (no occupation/role/experience questionnaire).
2. ZERO PII / raw content leaks:
   - Never includes raw human or assistant text, quotes, L3 `reason`, L2 `goal_summary`,
     `evidence_note`, `target`, file paths, workspace names, session IDs, ep_uids,
     emails, usernames, or machine identifiers.
   - Enforced programmatically by `audit_submission_privacy(payload)` before saving or uploading.
3. Official v3 payloads retain coarse counts, denominators, and public aliases.
   Legacy v2 package construction and previews remain available locally.
"""
from __future__ import annotations


import datetime as _dt
import hashlib
import json
import os
import platform
import re
import stat
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from metrics.facts import TOKEN_FIELDS
from pipeline.file_lock import exclusive_lock
from pipeline.redaction import redact_data, redact_text

from . import L2_SPEC_VERSION, L3_RUBRIC_VERSION, SCORING_VERSION
from .context_builder import load_snapshot_sessions
from .schemas import ACTOR_ATTRIBUTIONS, CHECKS, DIMENSIONS, EVENT_TYPES, EXCLUDED_ATTRIBUTIONS, STAGES, VERDICT_POINTS, normalize_target
from .scoring import (
    CAPTURE_DEGRADED_GAP_RATIO, aggregate_scores, coverage_credit_description,
    dimension_credit_description, dimension_status_description,
)
from .sampler import compute_snapshot_gap_stats

SUBMISSION_SCHEMA_VERSION = "3.0"
LEGACY_SUBMISSION_SCHEMA_VERSION = "2.0"

_MATERIAL_DOMAINS = ("backend_code", "frontend_ui", "docs_content", "config_scripts", "data_tables", "media_design", "other")

# Canonical public client identifiers allowed verbatim in anonymized submissions;
# any unrecognized/private client name is collapsed to "other".
CANONICAL_CLIENTS = frozenset(
    {
        "antigravity_app",
        "chatgpt",
        "claude_chat",
        "claude_code",
        "claude_cowork",
        "codex",
        "copilot_cli",
        "cue",
        "cursor",
        "deepseek_dsh",
        "doubao_web",
        "doubao_work",
        "gemini_desktop",
        "gemini_export",
        "kimi_code",
        "manus",
        "openclaw",
        "opencode",
        "perplexity_web",
        "qclaw",
        "qoder",
        "qwen_code",
        "qwen_work",
        "workbuddy",
    }
)

FORBIDDEN_KEY_NAMES = frozenset(
    {
        "user_text",
        "assistant_text",
        "text",
        "prompt",
        "content",
        "quote",
        "evidence_quote",
        "reason",
        "goal_summary",
        "evidence_note",
        "target",
        "workspace",
        "workspaces",
        "cwd",
        "path",
        "file_path",
        "session_id",
        "session_key",
        "ep_uid",
        "ep_uids",
        "candidate_id",
        "candidate_ids",
        "item_id",
        "item_ids",
        "run_id",
        "shard_id",
        "target_key",
        "binding",
        "cache_key",
        "input_sha256",
        "manifest_sha256",
        "snapshot_manifest_sha256",
        "prompt_sha256",
        "l2_records_sha256",
        "event_id",
        "message_id",
        "email",
        "username",
        "hostname",
        "sample_cases",
        "tier_examples",
        "top_weaknesses",
        "title",
    }
)

_PATH_RE = re.compile(r"(/Users/|/home/|[A-Za-z]:\\|\\\\|\\Users\\|/var/folders/|/private/var/)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9_.:/@+=-]{1,96}$")
_RESEARCH_STAGES = (*STAGES, "unscorable_evidence_gap", "unscorable_input_limit")


def _get_install_dedup_hash(*, enabled: bool = True, cache_path: Path | None = None) -> str | None:
    """Persist only a locally generated UUID and export its salted digest."""
    if not enabled:
        return None
    from .pipeline import _atomic_write_text

    path = cache_path if cache_path is not None else Path.home() / ".cache/else-human-bench/anon_install_id"
    path.parent.mkdir(parents=True, exist_ok=True)
    no_follow = getattr(os, "O_NOFOLLOW", 0)
    nonblocking = getattr(os, "O_NONBLOCK", 0)
    lock = path.with_name(f".{path.name}.lock")
    with os.fdopen(os.open(lock, os.O_RDWR | os.O_CREAT | no_follow | nonblocking, 0o600), "r+b") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Invalid anonymous installation cache lock.")
        with exclusive_lock(stream):
            try:
                with os.fdopen(os.open(path, os.O_RDONLY | no_follow | nonblocking), "r", encoding="utf-8") as source:
                    info = os.fstat(source.fileno())
                    if not stat.S_ISREG(info.st_mode) or (os.name == "posix" and info.st_mode & 0o077):
                        raise ValueError("Invalid anonymous installation cache permissions.")
                    raw_uuid = source.read(38).removesuffix("\n")
            except FileNotFoundError:
                raw_uuid = str(uuid.uuid4())
                _atomic_write_text(path, raw_uuid + "\n")
            try:
                identifier = uuid.UUID(raw_uuid)
            except (ValueError, UnicodeError):
                raise ValueError("Invalid anonymous installation cache. Delete the cache file to reset it.") from None
            if identifier.version != 4 or str(identifier) != raw_uuid:
                raise ValueError("Invalid anonymous installation cache. Delete the cache file to reset it.")
    return hashlib.sha256(f"else-human-bench:install:v1:{raw_uuid}".encode()).hexdigest()


def _canon_client(client: str | None) -> str:
    c = str(client or "").strip().lower()
    return c if c in CANONICAL_CLIENTS else "other"


def _os_family() -> str:
    sys_name = platform.system().lower()
    if "darwin" in sys_name or "mac" in sys_name:
        return "macos"
    if "windows" in sys_name:
        return "windows"
    if "linux" in sys_name:
        return "linux"
    return "other"


def _safe_model_label(raw: str | None) -> str | None:
    if not raw:
        return None
    s = str(raw).strip()
    if not s or _PATH_RE.search(s) or _EMAIL_RE.search(s) or _UUID_RE.search(s):
        return "redacted_custom_model"
    if not _SAFE_MODEL_RE.match(s):
        return "redacted_custom_model"
    return s


def _depth_bucket(turn_count: int) -> str:
    if turn_count <= 1:
        return "1"
    if turn_count <= 5:
        return "2-5"
    if turn_count <= 20:
        return "6-20"
    return "21+"


def _extract_month(ts: str | None) -> str | None:
    if not ts or not isinstance(ts, str):
        return None
    m = re.match(r"^(\d{4}-\d{2})", ts.strip())
    return m.group(1) if m else None


def _extract_date(ts: str | None) -> str | None:
    if not ts or not isinstance(ts, str):
        return None
    m = re.match(r"^(\d{4}-\d{2}-\d{2})", ts.strip())
    return m.group(1) if m else None


def _extract_m_telemetry(raw_telemetry: dict[str, Any] | None) -> dict[str, Any]:
    """Strictly whitelist aggregated M1–M5 metrics from raw_telemetry.json (ZERO paths/IDs/titles)."""
    if not isinstance(raw_telemetry, dict) or not raw_telemetry:
        return {}

    m1 = raw_telemetry.get("M1") or {}
    m2 = raw_telemetry.get("M2") or {}
    m3 = raw_telemetry.get("M3") or {}
    m4 = raw_telemetry.get("M4") or {}
    m5 = raw_telemetry.get("M5") or {}

    # M1
    sc = m1.get("session_counts") or {}
    tu = m1.get("tool_use") or {}
    tok_total = (m1.get("token_usage") or {}).get("total") or {}
    by_client_raw = sc.get("by_client") or {}
    clients_present = sorted({_canon_client(k) for k, v in by_client_raw.items() if v})

    # Top public models by token share (max 8, safe model IDs only)
    total_tokens = int(tok_total.get("total_tokens") or 0)
    top_models: list[dict[str, Any]] = []
    by_model_raw = (m1.get("token_usage") or {}).get("by_model") or []
    if isinstance(by_model_raw, list) and total_tokens > 0:
        agg_models: dict[str, int] = defaultdict(int)
        for item in by_model_raw:
            if not isinstance(item, dict):
                continue
            mid = _safe_model_label(item.get("model_id") or item.get("label")) or "unknown"
            agg_models[mid] += int(item.get("native_tokens") or 0)
        for mid, toks in sorted(agg_models.items(), key=lambda kv: -kv[1])[:8]:
            if toks > 0:
                top_models.append({"model": mid, "token_share_pct": round(toks / total_tokens * 100.0, 2)})

    depth_raw = m1.get("session_depth_distribution") or {}
    depth_counts = {
        "1": int((depth_raw.get("turn_1") or {}).get("count") or 0),
        "2-5": int((depth_raw.get("turn_2_5") or {}).get("count") or 0),
        "6-20": int((depth_raw.get("turn_6_20") or {}).get("count") or 0),
        "21+": int((depth_raw.get("turn_21_plus") or {}).get("count") or 0),
    }

    priced_tokens = int(tok_total.get("priced_tokens") or 0)
    priced_ratio_pct = round(priced_tokens / total_tokens * 100.0, 2) if total_tokens > 0 else None

    m1_safe = {
        "active_days": m1.get("active_days"),
        "substantive_active_days": m1.get("substantive_active_days"),
        "session_start_days": m1.get("session_start_days"),
        "sessions_total": sc.get("all_human_sessions_count"),
        "substantive_sessions_count": sc.get("substantive_sessions_count"),
        "multi_turn_substantive_count": sc.get("multi_turn_substantive_count"),
        "human_turns_total": m1.get("total_human_turns"),
        "attempted_steps": m1.get("attempted_steps"),
        "successful_steps": m1.get("total_successful_steps"),
        "error_steps": m1.get("error_steps"),
        "session_depth_counts": depth_counts,
        "tool_use_sessions": {
            "confirmed_used": tu.get("sessions_with_calls"),
            "confirmed_unused": tu.get("sessions_without_calls"),
            "unknown": tu.get("sessions_unknown"),
        },
        "token_usage": {
            "total_tokens": total_tokens,
            "priced_tokens": priced_tokens,
            "unpriced_tokens": int(tok_total.get("unpriced_tokens") or 0),
            "priced_ratio_pct": priced_ratio_pct,
            "priced_subtotal_usd": m1.get("priced_subtotal_usd"),
            "exact_split_shares": tok_total.get("exact_split_shares") or {},
            "top_models": top_models,
        },
        "client_count": len(clients_present),
        "clients_present": clients_present,
    }

    # M2
    nr_tot = (m2.get("native_runs") or {}).get("total") or {}
    exact = nr_tot.get("exact") or {}
    zero = nr_tot.get("confirmed_zero") or {}
    lb = nr_tot.get("positive_lower_bound") or {}
    unk = nr_tot.get("unknown") or {}
    cov_ov = ((m2.get("native_runs") or {}).get("coverage") or {}).get("overall") or {}
    total_inputs = int(cov_ov.get("human_inputs") or m1.get("total_human_turns") or 0)
    exact_inputs = int(exact.get("human_inputs") or 0)

    m2_safe = {
        "complete_runs": exact.get("runs"),
        "complete_run_inputs": exact_inputs,
        "complete_turn_coverage_pct": round(exact_inputs / total_inputs * 100.0, 2) if total_inputs > 0 else None,
        "mean_steps_per_input": round(float(exact["mean_observed_steps_per_input"]), 3)
        if exact.get("mean_observed_steps_per_input") is not None
        else None,
        "median_steps_per_run": exact.get("median_observed_steps_per_run"),
        "p90_steps_per_run": exact.get("p90_observed_steps_per_run"),
        "max_steps_per_run": exact.get("max_observed_steps_per_run"),
        "confirmed_zero_step_runs": zero.get("runs"),
        "lower_bound_only_runs": lb.get("runs"),
        "unknown_step_runs": unk.get("runs"),
    }

    # M3 (strictly counts & 7 fixed domain categories — NEVER workspace paths!)
    allowed_domains = _MATERIAL_DOMAINS
    mat_raw = m3.get("material_session_counts") or {}
    mat_counts = {k: int(mat_raw.get(k) or 0) for k in allowed_domains}
    ops_raw = m3.get("file_ops_domain_distribution") or {}
    ops_ratios = {
        k: round(float((ops_raw.get(k) or {}).get("ratio") or 0.0), 4)
        for k in allowed_domains
        if k in ops_raw
    }
    m3_safe = {
        "distinct_workspace_count": m3.get("workspaces_count"),
        "repeated_workspace_count_3plus": m3.get("repeated_workspaces_count"),
        "sessions_without_workspace": m3.get("sessions_without_workspace"),
        "sessions_with_observed_writes": m3.get("sessions_with_observed_writes"),
        "material_session_counts": mat_counts,
        "file_ops_domain_ratios": ops_ratios,
    }

    # M4
    m4_safe = {
        "interleaved_session_count": m4.get("interleaved_session_count"),
        "interleaved_session_ratio": round(float(m4["interleaved_session_ratio"]), 4)
        if m4.get("interleaved_session_ratio") is not None
        else None,
        "typical_concurrent_agents": m4.get("typical_concurrent_agents"),
        "peak_concurrent_agents": m4.get("peak_concurrent_agents"),
        "parallel_time_ratio": round(float(m4["parallel_time_ratio"]), 4)
        if m4.get("parallel_time_ratio") is not None
        else None,
        "sessions_with_execution_intervals": m4.get("sessions_with_execution_intervals"),
        "observed_execution_hours": round(float(m4["observed_execution_seconds"]) / 3600.0, 2)
        if m4.get("observed_execution_seconds") is not None
        else None,
    }

    # M5
    am = m5.get("asset_maintenance_count") or {}
    c2r = m5.get("codify_to_reuse_conversion") or {}
    ssr = m5.get("skill_and_script_reuse") or {}
    csh = m5.get("cross_session_handoff_ratio") or {}
    init_raw = ssr.get("receipt_sessions_by_initiator") or {}
    m5_safe = {
        "distinct_assets_maintained": am.get("unique_paths"),
        "asset_write_operations": am.get("file_write_operations"),
        "asset_maintenance_sessions": am.get("sessions"),
        "assets_reused_later": c2r.get("unique_reused_paths"),
        "assets_not_reused_visible": c2r.get("no_read_in_visible_followup"),
        "assets_insufficient_followup": c2r.get("insufficient_followup"),
        "method_invocation_sessions": ssr.get("sessions"),
        "human_requested_method_sessions": ssr.get("human_request_sessions"),
        "human_requested_and_observed_sessions": ssr.get("human_requested_and_observed_sessions"),
        "method_sessions_by_initiator": {
            "human": int(init_raw.get("human") or 0),
            "agent": int(init_raw.get("agent") or 0),
            "unknown": int(init_raw.get("unknown") or 0),
        },
        "explicit_handoff_sessions": csh.get("sessions"),
        "explicit_handoff_denominator": csh.get("denominator"),
    }

    return {
        "M1": m1_safe,
        "M2": m2_safe,
        "M3": m3_safe,
        "M4": m4_safe,
        "M5": m5_safe,
    }


def _pick(source: dict, *keys: str) -> dict:
    return {key: source.get(key) for key in keys}


def _extract_research_m_telemetry(raw: dict[str, Any]) -> dict[str, Any]:
    from .research_contract import normalize_public_model

    out = {}
    m1 = raw.get("M1") or {}
    if "M1" in raw:
        session_counts = m1.get("session_counts") or {}
        tool_use = m1.get("tool_use") or {}
        depth = m1.get("session_depth_distribution") or {}
        usage = m1.get("token_usage") or {}
        tokens = usage.get("total") or {}
        total_tokens = tokens.get("total_tokens")
        exact_split = tokens.get("exact_split_shares")
        known_models: Counter[str] = Counter()
        if total_tokens:
            for model in usage.get("by_model") or []:
                label, _ = normalize_public_model(model.get("model_id") or model.get("label"))
                if label is not None:
                    known_models[label] += model.get("native_tokens") or 0
        top_models = sorted(known_models.items(), key=lambda item: (-item[1], item[0]))[:8]
        out["M1"] = {
            **_pick(m1, "active_days", "substantive_active_days", "session_start_days", "attempted_steps", "error_steps"),
            "sessions_total": session_counts.get("all_human_sessions_count"),
            **_pick(session_counts, "substantive_sessions_count", "multi_turn_substantive_count"),
            "human_turns_total": m1.get("total_human_turns"),
            "successful_steps": m1.get("total_successful_steps"),
            "session_depth_counts": {
                bucket: (depth.get(key) or {}).get("count")
                for bucket, key in (("1", "turn_1"), ("2-5", "turn_2_5"), ("6-20", "turn_6_20"), ("21+", "turn_21_plus"))
            },
            "tool_use_sessions": {
                "confirmed_used": tool_use.get("sessions_with_calls"),
                "confirmed_unused": tool_use.get("sessions_without_calls"),
                "unknown": tool_use.get("sessions_unknown"),
            },
            "token_usage": {
                "total_tokens": total_tokens,
                "priced_tokens": tokens.get("priced_tokens") if total_tokens is not None else None,
                "unpriced_tokens": tokens.get("unpriced_tokens") if total_tokens is not None else None,
                "priced_subtotal_usd": m1.get("priced_subtotal_usd") if total_tokens is not None else None,
                "exact_split_shares": _pick(exact_split, *TOKEN_FIELDS) if exact_split is not None else None,
                "coverage": _pick(
                    usage.get("coverage") or {}, "sessions_total", "sessions_with_observed_usage",
                    "sessions_without_observed_usage", "sessions_with_session_only_usage",
                    "observed_turns", "total_turns",
                ),
                "top_models": [
                    {"model": model, "token_share_pct": round(count / total_tokens * 100.0, 2)}
                    for model, count in top_models if count > 0
                ],
            },
        }
        if "by_client" in session_counts:
            by_client = {}
            for client, counts in (session_counts.get("by_client") or {}).items():
                if isinstance(counts, dict):
                    sessions = counts.get("all_human_sessions_count")
                    turns = counts.get("human_turns")
                else:
                    sessions = counts if type(counts) is int else None
                    turns = None
                if sessions is None:
                    continue
                summary = by_client.setdefault(_canon_client(client), {"sessions": 0, "human_turns": 0})
                summary["sessions"] += sessions
                if turns is None or summary["human_turns"] is None:
                    summary["human_turns"] = None
                else:
                    summary["human_turns"] += turns
            out["M1"]["by_client"] = by_client
            out["M1"]["clients_present"] = sorted(by_client)

    m2 = raw.get("M2") or {}
    if m2:
        runs = m2.get("native_runs") or {}
        totals = runs.get("total") or {}
        exact = totals.get("exact") or {}
        coverage = (runs.get("coverage") or {}).get("overall") or {}
        out["M2"] = {
            "complete_runs": exact.get("runs"),
            "complete_run_inputs": exact.get("human_inputs"),
            "complete_run_steps": exact.get("observed_steps"),
            "total_inputs": coverage.get("human_inputs", m1.get("total_human_turns")),
            "median_steps_per_run": exact.get("median_observed_steps_per_run"),
            "p90_steps_per_run": exact.get("p90_observed_steps_per_run"),
            "max_steps_per_run": exact.get("max_observed_steps_per_run"),
            "confirmed_zero_step_runs": (totals.get("confirmed_zero") or {}).get("runs"),
            "lower_bound_only_runs": (totals.get("positive_lower_bound") or {}).get("runs"),
            "unknown_step_runs": (totals.get("unknown") or {}).get("runs"),
        }

    m3 = raw.get("M3") or {}
    if m3:
        material_sessions = m3.get("material_session_counts") or {}
        observed_writes = m3.get("sessions_with_observed_writes")
        write_operations = m3.get("file_write_operations")
        domain_operations = m3.get("file_ops_domain_distribution") or {}
        observed_materials = observed_writes or write_operations or any(material_sessions.values())
        session_count = (m1.get("session_counts") or {}).get("all_human_sessions_count")
        tool_history_complete_all = (m1.get("tool_use") or {}).get("sessions_unknown") == 0 and session_count is not None
        unlocated_writes = m3.get("successful_write_steps_without_path") or 0
        known_zero_materials = tool_history_complete_all and unlocated_writes == 0
        unobserved_material_count = 0 if known_zero_materials else None
        out["M3"] = {
            "distinct_workspace_count": m3.get("workspaces_count"),
            "repeated_workspace_count_3plus": m3.get("repeated_workspaces_count"),
            "sessions_without_workspace": m3.get("sessions_without_workspace"),
            "sessions_with_observed_writes": observed_writes,
            "locatable_write_operations": write_operations,
            "material_session_counts": {
                key: material_sessions.get(key, 0) if observed_materials else unobserved_material_count
                for key in _MATERIAL_DOMAINS
            },
            "file_ops_domain_counts": {
                key: (domain_operations.get(key) or {}).get("count", 0) if observed_materials else unobserved_material_count
                for key in _MATERIAL_DOMAINS
            },
        }

    m4 = raw.get("M4") or {}
    if m4:
        out["M4"] = {
            **_pick(
                m4, "interleaved_session_count", "sortable_sessions_count", "typical_concurrent_agents",
                "peak_concurrent_agents", "sessions_with_execution_intervals", "observed_execution_seconds",
            ),
            "observed_parallel_seconds": m4.get("parallel_seconds"),
        }

    m5 = raw.get("M5") or {}
    if m5:
        maintenance = m5.get("asset_maintenance_count") or {}
        reuse = m5.get("codify_to_reuse_conversion") or {}
        methods = m5.get("skill_and_script_reuse") or {}
        initiators = methods.get("receipt_sessions_by_initiator") or {}
        handoff = m5.get("cross_session_handoff_ratio") or {}
        out["M5"] = {
            "distinct_assets_maintained": maintenance.get("unique_paths"),
            "asset_write_operations": maintenance.get("file_write_operations"),
            "asset_maintenance_sessions": maintenance.get("sessions"),
            "assets_reused_later": reuse.get("unique_reused_paths"),
            "assets_not_reused_visible": reuse.get("no_read_in_visible_followup"),
            "assets_insufficient_followup": reuse.get("insufficient_followup"),
            "method_invocation_sessions": methods.get("sessions"),
            "method_invocation_unknown_sessions": methods.get("unknown_sessions"),
            "human_requested_method_sessions": methods.get("human_request_sessions"),
            "human_requested_and_observed_sessions": methods.get("human_requested_and_observed_sessions"),
            "method_sessions_by_initiator": _pick(initiators, "human", "agent", "unknown"),
            "explicit_handoff_sessions": handoff.get("sessions"),
            "explicit_handoff_denominator": handoff.get("denominator"),
            "explicit_handoff_unknown_sessions": handoff.get("unknown_sessions"),
        }

    return out


def _compute_attribution_and_event_counts(
    l2_sessions: list[dict[str, Any]],
    l3_sessions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Count L2 events and L3 attribution with the corresponding inclusion weights."""
    counts = {
        "episode_stage_counts": dict.fromkeys(_RESEARCH_STAGES, 0),
        "event_type_counts": dict.fromkeys(EVENT_TYPES, 0),
        "event_arc_counts": dict.fromkeys(EVENT_TYPES, 0),
        "actor_attribution_counts": {
            "global": dict.fromkeys(ACTOR_ATTRIBUTIONS, 0),
            "by_dimension": {dim: dict.fromkeys(ACTOR_ATTRIBUTIONS, 0) for dim in DIMENSIONS},
        },
    }
    weighted = {
        f"weighted_{key}": dict.fromkeys(counts[key], 0.0)
        for key in ("episode_stage_counts", "event_type_counts", "event_arc_counts")
    }
    weighted["weighted_actor_attribution_counts"] = {
        "global": dict.fromkeys(ACTOR_ATTRIBUTIONS, 0.0),
        "by_dimension": {dim: dict.fromkeys(ACTOR_ATTRIBUTIONS, 0.0) for dim in DIMENSIONS},
    }

    def count_l2(kind: str, bucket: str, weight: float) -> None:
        if bucket in counts[kind]:
            counts[kind][bucket] += 1
            weighted[f"weighted_{kind}"][bucket] += weight

    for s in l2_sessions:
        probability = s.get("session_inclusion_probability")
        weight = 1.0 / probability if isinstance(probability, (int, float)) and probability > 0 else 1.0
        for ep in s.get("episodes") or []:
            status = ep.get("evidence_status")
            stage = status if status in ("unscorable_evidence_gap", "unscorable_input_limit") else ep.get("stage")
            count_l2("episode_stage_counts", stage, weight)
            arc_events = {ev.get("event_type") for ev in ep.get("events") or []}
            for ev in ep.get("events") or []:
                count_l2("event_type_counts", ev.get("event_type"), weight)
            for et in arc_events:
                count_l2("event_arc_counts", et, weight)

    actor = counts["actor_attribution_counts"]
    actor_weighted = weighted["weighted_actor_attribution_counts"]

    def count_actor(check_id: str, attr: str, weight: float) -> None:
        if check_id in CHECKS and attr in actor["global"]:
            dim = CHECKS[check_id]["dimension"]
            actor["global"][attr] += 1
            actor["by_dimension"][dim][attr] += 1
            actor_weighted["global"][attr] += weight
            actor_weighted["by_dimension"][dim][attr] += weight

    verdict_rank = {"FAIL": 3, "BASIC": 2, "STRONG": 1}

    for s_l3 in l3_sessions:
        for ep in s_l3.get("episodes") or []:
            weight = ep.get("inclusion_weight", 1.0)
            for ex in ep.get("excluded_model_only") or []:
                count_actor(ex.get("check_id"), ex.get("actor_attribution") or "model_only_uncredited", weight)

            seen_ep: dict[tuple[str, str], dict] = {}
            for chk in ep.get("checks") or []:
                cid = chk.get("check_id")
                verdict = chk.get("verdict")
                if cid not in CHECKS:
                    continue
                if verdict == "EXCLUDED_MODEL_ONLY" or chk.get("actor_attribution") in EXCLUDED_ATTRIBUTIONS:
                    count_actor(cid, chk.get("actor_attribution") or "model_only_uncredited", weight)
                    continue
                if verdict == "PASS":
                    verdict = "STRONG"
                if verdict not in VERDICT_POINTS:
                    continue
                k = (cid, chk.get("candidate_id") or normalize_target(str(chk.get("target") or "")))
                if k not in seen_ep or verdict_rank[verdict] > verdict_rank[seen_ep[k]["verdict"]]:
                    seen_ep[k] = {**chk, "verdict": verdict}

            for (cid, _t), chk in seen_ep.items():
                count_actor(cid, chk.get("actor_attribution") or "human_authored", weight)

    return {**counts, **weighted}


def _slice_summary(l2_sub: list[dict], l3_sub: list[dict], capture_degraded: bool | None) -> dict[str, Any]:
    rep = aggregate_scores(l2_sub, l3_sub, capture_degraded_override=capture_degraded)
    comp = rep["composite"]
    cov = rep["coverage"]
    dims = {}
    for d in ("D1", "D2", "D3", "D4", "D5"):
        di = rep["dimensions"][d]
        dims[d] = {
            "score_pct": di["raw_score_pct"],
            "strong": di["strong"],
            "basic": di["basic"],
            "fail": di["fail"],
            "n": di["n"],
            "excluded_model_only": di["excluded_model_only"],
        }
    return {
        "sessions": cov["sessions_evaluated"],
        "turns": cov["total_turns"],
        "scorable_turns": cov["scorable_turns"],
        "valid_checks": comp["total_valid_checks"],
        "strong": comp["total_strong"],
        "basic": comp["total_basic"],
        "fail": comp["total_fail"],
        "excluded_model_only": cov["excluded_model_only_checks"],
        "raw_score_pct": comp["raw_score_pct"],
        "graduation_status": comp["graduation_status"],
        "dimensions": dims,
    }


def _snapshot_header(session):
    """Keep only what slicing needs. A header supplied without capture counts stays unknown."""
    turns = session.get("turns", [])
    ts = session.get("started_at") or (turns[0].get("timestamp") if turns else None)
    gap = compute_snapshot_gap_stats([session]) if "turns" in session else {}
    return {
        "client": session.get("client"), "session_id": session.get("session_id"), "started_at": ts,
        "is_system_noise": bool(session.get("is_system_noise")),
        "turn_count": gap.get("total_turns", session.get("turn_count")),
        "physical_gap_turns": gap.get("gap_turns", session.get("physical_gap_turns")),
    }


def _compute_slices(l2_sessions, l3_sessions, session_index, score_report):
    by_l2 = {tuple(s["session_key"]): s for s in l2_sessions}
    by_l3 = {tuple(s["session_key"]): s for s in l3_sessions}
    failed_l2 = {tuple(s["session_key"]) for s in score_report.get("failed_sessions", []) if s.get("session_key")}
    failed_l3 = defaultdict(set)
    for ep in score_report.get("failed_episodes", []):
        failed_l3[tuple(ep["session_key"])].add(ep["ep_uid"])
    source = session_index or {}
    keys = set(source) | set(by_l2) | failed_l2 | set(failed_l3)
    groups = {kind: defaultdict(list) for kind in ("by_client", "by_month", "by_session_depth")}
    for key in sorted(keys):
        header = source.get(key, {})
        if header.get("is_system_noise"):
            continue
        groups["by_client"][_canon_client(key[0])].append(key)
        month = _extract_month(header.get("started_at"))
        if month:
            groups["by_month"][month].append(key)
        depth = header.get("turn_count")
        if depth is None:
            depth = by_l2.get(key, {}).get("total_turns")
        if depth is not None:
            groups["by_session_depth"][_depth_bucket(int(depth))].append(key)

    global_degraded = bool(score_report.get("coverage", {}).get("capture_degraded"))
    result = {kind: {} for kind in groups}
    for kind, strata in groups.items():
        for name, members in sorted(strata.items()):
            l2 = [by_l2[key] for key in members if key in by_l2]
            l3 = [by_l3[key] for key in members if key in by_l3]
            snapshot_known = all(key in source for key in members)
            capture_known = snapshot_known and all(source[key].get("physical_gap_turns") is not None
                                                   for key in members)
            full_gap = None
            if capture_known:
                population_turns = sum(source[key]["turn_count"] for key in members)
                missing_turns = sum(source[key]["physical_gap_turns"] for key in members)
                full_gap = missing_turns / population_turns if population_turns else 0.0
            degraded = True if global_degraded else (full_gap > CAPTURE_DEGRADED_GAP_RATIO if full_gap is not None else None)
            summary = _slice_summary(l2, l3, degraded)
            completed = {key: sum(bool(ep.get("checks") or ep.get("not_triggered") or ep.get("excluded_model_only"))
                                  for ep in by_l3.get(key, {}).get("episodes", [])) for key in members}
            failed_ep = sum(len(failed_l3.get(key, ())) for key in members)
            failed_sessions = sum(key in failed_l2 for key in members)
            summary["coverage"] = {
                "snapshot_sessions": len(members) if snapshot_known else None,
                "snapshot_gap_ratio": full_gap,
                "capture_degraded": summary["graduation_status"] == "capture_degraded_unscored",
                "l2_requested_sessions": len(l2) + failed_sessions, "l2_completed_sessions": len(l2),
                "l2_failed_sessions": failed_sessions,
                "l3_selected_sessions": sum(bool(n or failed_l3.get(key)) for key, n in completed.items()),
                "l3_sessions_with_completed_episodes": sum(n > 0 for n in completed.values()),
                "l3_fully_completed_sessions": sum(n > 0 and not failed_l3.get(key) for key, n in completed.items()),
                "l3_selected_episodes": sum(completed.values()) + failed_ep,
                "l3_completed_episodes": sum(completed.values()), "l3_failed_episodes": failed_ep,
            }
            result[kind][name] = summary
    return result


def _extract_judge_calibration(
    score_report: dict[str, Any],
    *,
    l2_sessions: list[dict[str, Any]] | None = None,
    l3_sessions: list[dict[str, Any]] | None = None,
    execution_mode: str | None = None,
    host_harness: str | None = None,
) -> dict[str, Any]:
    routing = score_report.get("routing") or {}
    l2_can = routing.get("l2_canary") or {}
    l3_can = routing.get("l3_canary") or {}

    comp = score_report.get("composite") or {}
    cov = score_report.get("coverage") or {}
    n_valid = int(comp.get("total_valid_checks") or 0)
    n_excl = int(cov.get("excluded_model_only_checks") or 0)
    n_total = n_valid + n_excl

    def _non_unknown(*vals: Any) -> str | None:
        for v in vals:
            s = str(v or "").strip()
            if s and s.lower() != "unknown":
                return s
        return None

    l2_sess_model = next((x.get("judge_model") for x in (l2_sessions or []) if x.get("judge_model")), None)
    l3_sess_model = next((x.get("judge_model") for x in (l3_sessions or []) if x.get("judge_model")), None)
    raw_l2_model = _non_unknown(score_report.get("l2_model"), routing.get("l2_model"), l2_sess_model, score_report.get("judge_model"))
    raw_l3_model = _non_unknown(score_report.get("l3_model"), routing.get("l3_model"), l3_sess_model, score_report.get("judge_model"))

    inferred_mode = execution_mode or routing.get("execution_mode")
    if not inferred_mode:
        l3_cand_backend = ((routing.get("l3_candidate") or {}).get("backend") or "").lower()
        if "http" in l3_cand_backend:
            inferred_mode = "explicit_api"
        elif "subagent" in str(raw_l3_model or "").lower():
            inferred_mode = "host_subagent"
        else:
            inferred_mode = "local_cli"

    inferred_host = host_harness or routing.get("host_harness") or "unknown"

    def _safe_canary_block(can: dict[str, Any], kind: str) -> dict[str, Any] | None:
        if not can:
            return None
        if kind == "l2":
            return {
                "passed": bool(can.get("passed")),
                "hard_guards_passed": bool(can.get("hard_guards_passed")),
                "valid_cases": can.get("valid_cases"),
                "total_cases": can.get("total_cases"),
                "stage_accuracy": can.get("stage_accuracy"),
                "event_recall": can.get("event_recall"),
                "forbidden_failure_count": len(can.get("forbidden_failures") or []),
            }
        return {
            "passed": bool(can.get("passed")),
            "hard_guards_passed": bool(can.get("hard_guards_passed")),
            "valid_cases": can.get("valid_cases"),
            "total_cases": can.get("total_cases"),
            "verdict_agreement": can.get("verdict_agreement"),
            "leniency_bias": can.get("leniency_bias"),
            "guard_failure_count": len(can.get("guard_failures") or []),
        }

    return {
        "host_harness": str(inferred_host)[:48],
        "execution_mode": str(inferred_mode)[:32],
        "l2_model": _safe_model_label(raw_l2_model),
        "l3_model": _safe_model_label(raw_l3_model),
        "calibration_status": str(routing.get("calibration_status") or "unknown")[:32],
        "canary_suite_id": str(l3_can.get("canary_suite_id") or l2_can.get("canary_suite_id") or "")[:64] or None,
        "canary_sha256": str(l3_can.get("canary_sha256") or l2_can.get("canary_sha256") or "")[:16] or None,
        "l2_canary": _safe_canary_block(l2_can, "l2"),
        "l3_canary": _safe_canary_block(l3_can, "l3"),
        "verdict_mix_rates": {
            "strong_rate": round(int(comp.get("total_strong") or 0) / n_valid, 4) if n_valid > 0 else None,
            "basic_rate": round(int(comp.get("total_basic") or 0) / n_valid, 4) if n_valid > 0 else None,
            "fail_rate": round(int(comp.get("total_fail") or 0) / n_valid, 4) if n_valid > 0 else None,
            "excluded_of_all_rate": round(n_excl / n_total, 4) if n_total > 0 else None,
        },
    }


def audit_submission_privacy(payload: dict[str, Any]) -> list[str]:
    """Recursively verify that an anonymous submission payload contains ZERO PII, paths, raw text, or IDs.

    Returns a list of violation descriptions; an empty list means the payload passed all privacy checks.
    """
    counts = Counter()
    redact_data(payload, counts)
    if counts:
        # Report categories only, including when a caller has edited the anonymous file.
        return [f"Credential detected: {kind} ({count})" for kind, count in sorted(counts.items())]
    violations: list[str] = []

    def _walk(node: Any, trail: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                ks = str(k)
                kl = ks.lower()
                child_trail = f"{trail}.{ks}" if trail else ks
                if kl in FORBIDDEN_KEY_NAMES:
                    violations.append(f"Forbidden key name at {child_trail}")
                if _PATH_RE.search(ks):
                    violations.append(f"Path-like string in key at {child_trail}")
                if _EMAIL_RE.search(ks):
                    violations.append(f"Email-like string in key at {child_trail}")
                if _UUID_RE.search(ks):
                    violations.append(f"UUID-like string in key at {child_trail}")
                _walk(v, child_trail)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{trail}[{idx}]")
        elif isinstance(node, str):
            # Allow ephemeral random submission_id UUID at exact allowed path only.
            if trail == "submission_meta.submission_id":
                return
            if len(node) > 120:
                violations.append(f"Suspiciously long string ({len(node)} chars) at {trail}")
            if _PATH_RE.search(node):
                violations.append(f"Local file path detected at {trail}")
            if _EMAIL_RE.search(node):
                violations.append(f"Email address detected at {trail}")
            if _UUID_RE.search(node):
                violations.append(f"Raw UUID detected at {trail}")

    _walk(payload, "")
    return violations


def build_anonymous_submission(
    score_report: dict[str, Any],
    l2_sessions: list[dict[str, Any]],
    l3_sessions: list[dict[str, Any]],
    *,
    raw_telemetry: dict[str, Any] | None = None,
    canonical_sessions: list[dict[str, Any]] | None = None,
    execution_mode: str | None = None,
    host_harness: str | None = None,
    submission_id: str | None = None,
) -> dict[str, Any]:
    """Build the legacy v2 local package."""
    comp = score_report["composite"]
    cov = score_report["coverage"]

    # Clean per-dimension & per-check summaries (strictly numeric/enum, zero example quotes/cases)
    dimensions_clean: dict[str, Any] = {}
    for d in ("D1", "D2", "D3", "D4", "D5"):
        di = score_report["dimensions"][d]
        entry: dict[str, Any] = {
            "raw_score_pct": di.get("raw_score_pct"),
            "effective_score_pct": di.get("effective_score_pct")
            if d == "D2"
            else (round(di["effective_score"] * 100.0, 2) if di.get("effective_score") is not None else None),
            "strong": int(di.get("strong") or 0),
            "basic": int(di.get("basic") or 0),
            "fail": int(di.get("fail") or 0),
            "n": int(di.get("n") or 0),
            "excluded_model_only": int(di.get("excluded_model_only") or 0),
            "source_blind_spot": bool(di.get("source_blind_spot", False)),
        }
        dimensions_clean[d] = entry

    checks_clean: dict[str, Any] = {}
    for cid in CHECKS:
        ci = score_report["checks"][cid]
        checks_clean[cid] = {
            "dimension": ci["dimension"],
            "strong": int(ci["strong"]),
            "basic": int(ci["basic"]),
            "fail": int(ci["fail"]),
            "n": int(ci["n"]),
            "score_pct": ci["score_pct"],
            "strong_rate_pct": ci["strong_rate_pct"],
            "non_fail_rate_pct": ci["non_fail_rate_pct"],
            "excluded_model_only": int(ci["excluded_model_only"]),
            "not_triggered_count": int(ci["not_triggered_count"]),
        }

    behavior = _compute_attribution_and_event_counts(l2_sessions, l3_sessions)

    session_index: dict[tuple[str, str], dict[str, Any]] | None = None
    if canonical_sessions:
        session_index = {(str(s.get("client")), str(s.get("session_id"))): _snapshot_header(s) for s in canonical_sessions}

    slices = _compute_slices(l2_sessions, l3_sessions, session_index, score_report)

    # Observation date bounds (YYYY-MM-DD only, never exact timestamps)
    win = (raw_telemetry or {}).get("window") or {}
    m1_span = ((raw_telemetry or {}).get("M1") or {}).get("active_span") or []
    first_date = _extract_date(m1_span[0]) if len(m1_span) >= 1 else None
    last_date = _extract_date(m1_span[1]) if len(m1_span) >= 2 else None
    observed_span_days: int | None = None
    if first_date and last_date:
        try:
            d0 = _dt.date.fromisoformat(first_date)
            d1 = _dt.date.fromisoformat(last_date)
            observed_span_days = max(1, (d1 - d0).days + 1)
        except ValueError:
            observed_span_days = None

    now_utc = _dt.datetime.now(_dt.timezone.utc).replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:00:00Z")

    sampling_raw = score_report.get("sampling") or {}
    eps = sampling_raw.get("episodes") or {}
    sampling_clean = {
        "policy": str(sampling_raw.get("policy") or "full_scorable")[:64],
        "total_snapshot_sessions": sampling_raw.get("total_snapshot_sessions"),
        "total_scorable_sessions": sampling_raw.get("total_scorable_sessions"),
        "sampled_sessions": sampling_raw.get("sampled_sessions"),
        "completed_sessions": cov.get("sessions_evaluated"),
        "weighted": bool(comp.get("horvitz_thompson_weighted")),
        "episodes": {k: eps.get(k) for k in ("total_episodes", "eligible_episodes", "selected_episodes", "completed_episodes")},
        "dimension_coverage": {
            d: {k: int(v.get(k, 0)) for k in ("eligible", "selected")}
            for d, v in eps.get("dimension_coverage", {}).items() if d in dimensions_clean
        },
    }
    execution_stats = cov.get("execution") or {}
    execution = {k: execution_stats[k] for k in (
        "l2_requested_sessions", "l2_completed_sessions", "l2_failed_sessions",
        "l2_planned_windows", "l2_completed_windows", "l3_selected_episodes",
        "l3_completed_episodes", "l3_failed_episodes", "l3_execution_gap_ratio",
        "affected_sessions", "gap_ratio",
    ) if type(execution_stats.get(k)) in (int, float)}

    payload: dict[str, Any] = {
        "submission_meta": {
            "schema_version": LEGACY_SUBMISSION_SCHEMA_VERSION,
            "submission_id": submission_id or str(uuid.uuid4()),
            "submitted_at_utc_hour": now_utc,
            "os_family": _os_family(),
            "bench_versions": {
                "l1_revision": (raw_telemetry or {}).get("l1_revision"),
                "metrics_revision": (raw_telemetry or {}).get("metrics_revision"),
                "l2_spec_version": score_report.get("l2_spec_version") or L2_SPEC_VERSION,
                "l3_rubric_version": score_report.get("l3_rubric_version") or L3_RUBRIC_VERSION,
                "scoring_version": score_report.get("scoring_version") or SCORING_VERSION,
            },
            "observation_window": {
                "since_date": _extract_date(win.get("since_inclusive")),
                "until_date": _extract_date(win.get("until_exclusive")),
                "observed_first_date": first_date,
                "observed_last_date": last_date,
                "observed_span_days": observed_span_days,
            },
        },
        "judge_calibration": _extract_judge_calibration(
            score_report,
            l2_sessions=l2_sessions,
            l3_sessions=l3_sessions,
            execution_mode=execution_mode,
            host_harness=host_harness,
        ),
        "capability_profile": {
            "composite": {
                "raw_score_pct": comp.get("raw_score_pct"),
                "final_score_pct": comp.get("final_score_pct"),
                "missing_dimensions": [d for d in comp.get("missing_dimensions", []) if d in dimensions_clean],
                "graduation_status": comp.get("graduation_status"),
                "graduation_threshold": comp.get("graduation_threshold"),
                "total_valid_checks": int(comp.get("total_valid_checks") or 0),
                "total_strong": int(comp.get("total_strong") or 0),
                "total_basic": int(comp.get("total_basic") or 0),
                "total_fail": int(comp.get("total_fail") or 0),
                "total_excluded_model_only": int(cov.get("excluded_model_only_checks") or 0),
            },
            "dimensions": dimensions_clean,
            "checks": checks_clean,
            "actor_attribution_counts": behavior["actor_attribution_counts"],
            "episode_stage_counts": dict(cov.get("episode_stage_counts") or {}),
            "event_type_counts": behavior["event_type_counts"],
            "coverage": {
                "sessions_evaluated": int(cov.get("sessions_evaluated") or 0),
                "total_turns": int(cov.get("total_turns") or 0),
                "scorable_turns": int(cov.get("scorable_turns") or 0),
                "s0_turns": int(cov.get("s0_turns") or 0),
                "unscorable_evidence_gap_turns": int(cov.get("unscorable_evidence_gap_turns") or 0),
                "input_limit_turns": int(cov.get("input_limit_turns") or 0),
                "input_limit_sessions": int(cov.get("input_limit_sessions") or 0),
                "evidence_gap_ratio": cov.get("evidence_gap_ratio"),
                "d5_blind_spot_sessions": int(cov.get("d5_blind_spot_sessions") or 0),
                "claude_blind_openings": int(cov.get("claude_blind_openings") or 0),
                "project_blind_excluded_candidates": {cid: int((cov.get("project_blind_excluded_candidates") or {}).get(cid, 0))
                                                       for cid in ("D1-C1", "D1-C3")},
                "capture_degraded": bool(cov.get("capture_degraded", False)),
                "sampling": sampling_clean,
                "execution": execution,
            },
        },
        "slices": slices,
        "telemetry_m_summary": _extract_m_telemetry(raw_telemetry),
    }

    violations = audit_submission_privacy(payload)
    if violations:
        raise ValueError(
            "Anonymous submission failed privacy self-audit! Refusing to emit payload: "
            + "; ".join(violations[:10])
        )
    return payload


def _research_calibration(
    report: dict,
    l2_sessions: list[dict],
    l3_sessions: list[dict],
    execution_mode: str | None,
    host_harness: str | None,
) -> dict:
    from .research_contract import normalize_public_model, public_label

    routing = report.get("routing") or {}
    status = routing.get("calibration_status")
    mode = execution_mode or routing.get("execution_mode")
    result = {
        "host_harness": public_label(host_harness or routing.get("host_harness"), "host"),
        "execution_mode": mode if mode in ("local_cli", "host_subagent", "explicit_api") else None,
        "calibration_status": status if status in ("calibrated", "partial_calibrated", "uncalibrated", "skipped") else None,
    }
    for stage, rows, probe_fields, failures_key, failure_count_key in (
        ("l2", l2_sessions, ("stage_accuracy", "event_recall"), "forbidden_failures", "forbidden_failure_count"),
        ("l3", l3_sessions, ("verdict_agreement", "leniency_bias"), "guard_failures", "guard_failure_count"),
    ):
        model_key = f"{stage}_model"
        session_model = next((row["judge_model"] for row in rows if row.get("judge_model")), None)
        candidate = routing.get(f"{stage}_candidate") or {}
        parsed = [normalize_public_model(raw) for raw in (report.get(model_key), routing.get(model_key), session_model)]
        result[model_key] = next((label for label, _ in parsed if label is not None), None)
        recorded_effort = candidate.get("effort")
        result[f"{stage}_reasoning_effort"] = (
            recorded_effort if recorded_effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
            else next((effort for _, effort in parsed if effort is not None), None)
        )
        probe = routing.get(f"{stage}_canary") or {}
        failures = probe.get(failures_key)
        result[f"{stage}_canary"] = {
            **_pick(probe, "passed", "hard_guards_passed", "valid_cases", "total_cases", *probe_fields),
            failure_count_key: len(failures) if isinstance(failures, list) else None,
        } if probe else None
    l3_probe = routing.get("l3_canary") or {}
    l2_probe = routing.get("l2_canary") or {}
    for key, pattern in (("canary_suite_id", r"[a-z0-9][a-z0-9._-]{0,63}"), ("canary_sha256", r"[0-9a-f]{16}")):
        value = l3_probe.get(key) or l2_probe.get(key) or routing.get(key)
        public_value = value[:16] if key == "canary_sha256" and isinstance(value, str) else value
        result[key] = public_value if isinstance(public_value, str) and re.fullmatch(pattern, public_value) else None
    return result


def _research_coverage(report: dict) -> dict:
    coverage = report["coverage"]
    sampling = report.get("sampling") or {}
    episodes = sampling.get("episodes") or {}
    l3_sampling = _pick(episodes, "total_episodes", "eligible_episodes", "selected_episodes", "completed_episodes")
    if "unit" in episodes:
        l3_sampling["unit"] = episodes["unit"]
        if "limit" in episodes:
            l3_sampling["limit"] = episodes["limit"]
        else:
            native_limit = "max_decisions" if episodes["unit"] == "decision_point" else "max_episodes"
            if native_limit in episodes:
                l3_sampling["limit"] = episodes[native_limit]
    execution = coverage.get("execution") or {}
    full_gap = sampling.get("full_snapshot_gap_stats")
    sampling_policy = sampling.get("policy")
    execution_status = report.get("execution_status")
    blind_spots = coverage.get("project_blind_excluded_candidates") or {}
    return {
        **_pick(
            coverage, "sessions_evaluated", "total_turns", "scorable_turns", "s0_turns",
            "unscorable_evidence_gap_turns", "input_limit_turns", "input_limit_sessions",
            "evidence_gap_ratio", "d5_blind_spot_sessions", "claude_blind_openings",
        ),
        "project_blind_excluded_candidates": {
            key: blind_spots.get(key, 0) for key in ("D1-C1", "D1-C3")
        },
        "capture_degraded": bool(coverage.get("capture_degraded")),
        "execution_degraded": bool(coverage.get("execution_degraded")),
        "execution_status": execution_status if execution_status in ("completed", "partial") else None,
        "full_snapshot_gap_stats": _pick(full_gap, "non_noise_sessions", "total_turns", "gap_turns") if full_gap else None,
        "sampling": {
            "policy": sampling_policy if sampling_policy in ("full_scorable", "stratified", "stratified_sessions") else None,
            **_pick(sampling, "total_snapshot_sessions", "total_scorable_sessions", "sampled_sessions"),
            "completed_sessions": coverage.get("sessions_evaluated"),
            "weighted": bool(report["composite"].get("horvitz_thompson_weighted")),
            "filtered_run": bool(sampling.get("filtered_run")),
            "episodes": l3_sampling,
            "dimension_coverage": {
                dim: _pick(counts, "eligible", "selected")
                for dim, counts in (episodes.get("dimension_coverage") or {}).items() if dim in DIMENSIONS
            },
        },
        "execution": {
            key: execution[key]
            for key in (
                "l2_requested_sessions", "l2_completed_sessions", "l2_failed_sessions", "l2_failure_ratio",
                "l2_planned_windows", "l2_completed_windows", "l3_selected_episodes",
                "l3_completed_episodes", "l3_failed_episodes", "l3_execution_gap_ratio",
                "affected_sessions", "gap_ratio",
            ) if key in execution
        },
    }


def _research_observation_window(raw: dict) -> dict:
    configured = raw.get("window") or {}
    active_span = (raw.get("M1") or {}).get("active_span") or []
    span_days = None
    if len(active_span) >= 2:
        first, last = map(_extract_date, active_span[:2])
        if first and last:
            try:
                days = (_dt.date.fromisoformat(last) - _dt.date.fromisoformat(first)).days
                span_days = days + 1 if days >= 0 else None
            except ValueError:
                pass
    return {
        "since_month": _extract_month(configured.get("since_inclusive")),
        "until_month": _extract_month(configured.get("until_exclusive")),
        "observed_span_days": span_days,
    }


def _require_research_telemetry(raw: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(raw, dict) or not isinstance(raw.get("M1"), dict):
        raise ValueError("Research submissions require M1 telemetry. Supply the bound Phase 1 --snapshot.")
    return raw


def build_research_submission(
    score_report: dict[str, Any],
    l2_sessions: list[dict[str, Any]],
    l3_sessions: list[dict[str, Any]],
    *,
    raw_telemetry: dict[str, Any] | None = None,
    execution_mode: str | None = None,
    host_harness: str | None = None,
    submission_id: str | None = None,
    install_dedup_hash: str | None = None,
) -> dict[str, Any]:
    """Build an official v3 package with counts and no date or client slices."""
    from .research_contract import validate_research_submission

    raw = _require_research_telemetry(raw_telemetry)
    composite = score_report["composite"]
    weighted = bool(composite.get("horvitz_thompson_weighted"))
    checks = {}
    for check_id in CHECKS:
        check = score_report["checks"][check_id]
        counts = _pick(check, "strong", "basic", "fail", "excluded_model_only", "not_triggered_count")
        masses = {
            f"weighted_{tier}": check.get(f"weighted_{tier}", None if weighted else counts[tier])
            for tier in ("strong", "basic", "fail")
        }
        weight_sq_sum = check.get("weight_sq_sum", None if weighted else sum(counts[tier] for tier in ("strong", "basic", "fail")))
        checks[check_id] = {**counts, **masses, "weight_sq_sum": weight_sq_sum}

    bench_versions = {
        **_pick(raw, "l1_revision", "metrics_revision"),
        **_pick(score_report, "l2_spec_version", "l3_rubric_version", "scoring_version"),
    }
    sampling_design_version = (score_report.get("sampling") or {}).get("sampling_design_version")
    if sampling_design_version is not None:
        bench_versions["sampling_design_version"] = sampling_design_version

    behavior = _compute_attribution_and_event_counts(l2_sessions, l3_sessions)
    payload = {
        "submission_meta": {
            "schema_version": SUBMISSION_SCHEMA_VERSION,
            "submission_id": submission_id or str(uuid.uuid4()),
            "install_dedup_hash": install_dedup_hash,
            "os_family": _os_family(),
            "bench_versions": bench_versions,
            "observation_window": _research_observation_window(raw),
        },
        "judge_calibration": _research_calibration(score_report, l2_sessions, l3_sessions, execution_mode, host_harness),
        "capability_profile": {
            "composite": _pick(
                composite, "graduation_status", "final_score_pct", "reliable_dimensions_count", "blind_spot_dimensions"
            ),
            "dimensions": {
                dim: _pick(score_report["dimensions"][dim], "raw_score_pct", "credit_score_pct", "effective_n", "source_blind_spot")
                for dim in DIMENSIONS
            },
            "checks": checks,
            **behavior,
            "coverage": _research_coverage(score_report),
        },
        "telemetry_m_summary": _extract_research_m_telemetry(raw),
    }
    validate_research_submission(payload)
    violations = audit_submission_privacy(payload)
    if violations:
        raise ValueError("Research submission failed privacy self-audit: " + "; ".join(violations[:10]))
    return payload


def load_bound_snapshot(report: dict, snapshot_dir: Path | str, *, project_session=None):
    """Load optional source context only when it belongs to this evaluation."""
    version = str(report.get("scoring_version") or report.get("l2_spec_version") or "0").split(".")[0]
    strict = version.isdigit() and int(version) >= 3
    expected = report.get("snapshot_manifest_sha256")
    if not isinstance(expected, str) or re.fullmatch(r"[a-f0-9]{64}", expected) is None:
        if strict:
            raise ValueError("Evaluation does not identify its source snapshot; refusing to attach external data.")
        return [], {}, False
    try:
        sessions, raw, identity = load_snapshot_sessions(snapshot_dir, project_session=project_session)
        if identity != expected:
            raise ValueError("Supplied snapshot does not match the evaluation's source digest.")
    except (OSError, ValueError):
        if strict:
            raise
        return [], {}, False
    return sessions, raw, True


def _save_research_package(target: Path, payload: dict) -> dict:
    from .pipeline import _atomic_write_text

    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(f".{target.name}.lock")
    with lock_path.open("ab") as lock, exclusive_lock(lock):
        previous_text = None
        try:
            previous_text = target.read_text(encoding="utf-8")
            previous = json.loads(previous_text)
            previous_id = previous["submission_meta"]["submission_id"]
            candidate = {**payload, "submission_meta": {**payload["submission_meta"], "submission_id": previous_id}}
            parsed_id = uuid.UUID(previous_id)
            if parsed_id.version == 4 and str(parsed_id) == previous_id and candidate == previous:
                payload = candidate
        except (FileNotFoundError, ValueError, TypeError, KeyError, AttributeError):
            pass
        serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if serialized != previous_text or target.stat().st_mode & 0o077:
            _atomic_write_text(target, serialized)
    return payload


def build_and_save_submission(
    eval_dir: Path | str,
    *,
    snapshot_dir: Path | str | None = None,
    output_path: Path | str | None = None,
    execution_mode: str | None = None,
    host_harness: str | None = None,
    install_id_enabled: bool = True,
) -> tuple[dict[str, Any], Path]:
    """Write a privacy-audited submission using the evaluation and its v3 source snapshot."""
    edir = Path(eval_dir)
    score_report = json.loads((edir / "score_report.json").read_text(encoding="utf-8"))
    # The v3 wire format carries both historical and fixed-denominator scores.
    is_research = str(score_report.get("scoring_version", "")).split(".")[0] in {"3", "4"}
    if is_research and snapshot_dir is None:
        raise ValueError("Research submissions require M1 telemetry. Supply the bound Phase 1 --snapshot.")
    with (edir / "l2_episodes.jsonl").open(encoding="utf-8") as fh:
        l2_sessions = [json.loads(l) for l in fh if l.strip()]
    with (edir / "l3_judgements.jsonl").open(encoding="utf-8") as fh:
        l3_sessions = [json.loads(l) for l in fh if l.strip()]

    if is_research:
        expected = score_report.get("snapshot_manifest_sha256")
        if not expected or any(row.get("snapshot_manifest_sha256") != expected for row in l2_sessions + l3_sessions):
            raise ValueError("Evaluation records do not belong to the scored snapshot.")
    raw_telemetry: dict[str, Any] | None = None
    canonical_sessions: list[dict[str, Any]] | None = None
    if snapshot_dir is not None:
        canonical_sessions, raw_telemetry, _ = load_bound_snapshot(
            score_report, snapshot_dir, project_session=_snapshot_header
        )

    scope = {"raw_telemetry": raw_telemetry, "execution_mode": execution_mode, "host_harness": host_harness}
    target = Path(output_path) if output_path is not None else (edir / "anonymous_submission.json")
    if is_research:
        _require_research_telemetry(raw_telemetry)
        install_dedup_hash = _get_install_dedup_hash(enabled=install_id_enabled)
        payload = build_research_submission(
            score_report, l2_sessions, l3_sessions, install_dedup_hash=install_dedup_hash, **scope,
        )
        return _save_research_package(target, payload), target
    else:
        payload = build_anonymous_submission(
            score_report, l2_sessions, l3_sessions, canonical_sessions=canonical_sessions, **scope,
        )
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload, target


def render_submission_preview(payload: dict[str, Any], file_path: Path | str | None = None) -> str:
    """Summarize the local research package without disclosing its private receipt."""
    cap = payload["capability_profile"]
    comp = cap["composite"]
    cov = cap["coverage"]
    jc = payload["judge_calibration"]
    dims = cap["dimensions"]
    m1 = (payload.get("telemetry_m_summary") or {}).get("M1") or {}
    size_kb = round(len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) / 1024.0, 1)
    is_research = payload["submission_meta"]["schema_version"] == SUBMISSION_SCHEMA_VERSION
    n = sum(row[tier] for row in cap["checks"].values() for tier in ("strong", "basic", "fail")) if is_research else comp["total_valid_checks"]
    summaries = "事件与观测覆盖汇总" if is_research else "客户端/月度/深度汇总分布"

    total_label = f"{comp['final_score_pct']}%" if comp.get("final_score_pct") is not None else "未评分"
    versions = payload["submission_meta"].get("bench_versions") or {}
    scoring_version = versions.get("scoring_version")
    dimension_lines = []
    for dimension, info in dims.items():
        score = info["raw_score_pct"]
        display = f"{score:.1f}%" if score is not None else dimension_status_description(info, scoring_version)
        credit_note = dimension_credit_description(info, scoring_version)
        if credit_note and comp.get("final_score_pct") is not None:
            display += f"，{credit_note}"
        dimension_lines.append(f"{dimension} {display}")
    dim_str = " / ".join(dimension_lines)
    lines = [
        f"匿名统计包已生成并通过本地隐私自检（约 `{size_kb} KB`，0 条隐私违规）：",
        f"- **将包含**：五维与 12 题聚合计数（综合 `{total_label}`，{dim_str}，有效题 `N={n}`）、{summaries}、M1–M5 汇总数字（{cov['sessions_evaluated']} 场 / 活跃 {m1.get('active_days', '—')} 天）、以及裁判校准信息（`{jc.get('l3_model')}` / `{jc.get('execution_mode')}`）。",
        "- **绝不包含**：任何对话原文、摘录、判分理由、本地路径、项目名、会话 ID、邮箱或问卷自填信息。",
    ]
    if is_research and comp.get("final_score_pct") is not None:
        lines.append(f"- 计分 v{scoring_version}。{coverage_credit_description(versions)}")
    if file_path:
        lines.append(f"- **本地文件**：`{redact_text(str(file_path))}`（你可以随时打开核查完整内容）")
    return "\n".join(lines)
