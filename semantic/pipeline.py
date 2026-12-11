"""End-to-end Phase 2 orchestrator: L1 snapshot -> L2 segmentation -> L3 judging -> v2 scoring."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pipeline.redaction import redact_data, redact_text

from . import L3_RUBRIC_VERSION
from .cache import SemanticCache
from .concurrency import AdaptiveConcurrencyGate, is_rate_limit_error
from .context_builder import SnapshotEvidence, SessionView, build_session_view, index_session_turns, load_snapshot_sessions
from .l2_segmenter import get_cached_l2, pack_l2_work_units, segment_session, segment_sessions_batch
from .l3_judge import decision_point_id, judge_decision_point, judge_episode
from .llm_client import LLMBackend
from .sampler import (
    DEFAULT_MAX_DECISIONS,
    DEFAULT_MAX_EPISODES,
    DEFAULT_MAX_SESSIONS,
    SAMPLING_DESIGN_VERSION,
    compute_snapshot_gap_stats,
    plan_decision_sample,
    plan_episode_sample,
    plan_semantic_sample,
)
from .scoring import CAPTURE_DEGRADED_GAP_RATIO, aggregate_scores, render_profile_markdown


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _extract_d5_session_context(raw_telemetry: dict, client: str, session_id: str) -> dict:
    m5 = raw_telemetry.get("M5") or {}
    ctx: dict[str, Any] = {}
    handoffs = (m5.get("cross_session_handoff_ratio") or {}).get("by_session") or {}
    key = f"{client}/{session_id}"
    if key in handoffs:
        ctx["m5_explicit_handoff_evidence"] = handoffs[key]
    return ctx


def select_stratified_sessions(
    sessions: list[dict],
    target_n: int,
    *,
    seed: int = 20261127,
) -> list[dict]:
    """Deterministically sample `target_n` scorable sessions stratified by month and depth."""
    return plan_semantic_sample(sessions, max_sessions=target_n, salt=str(seed)).selected_sessions


class _MeteredBackend(LLMBackend):
    """Count physical attempts, including retries and unsuccessful requests, at dispatch."""
    def __init__(self, delegate, gate):
        self.delegate = delegate
        self.gate = gate
        self.calls = 0
        self.lock = threading.Lock()
        self.backend_name = delegate.backend_name

    @property
    def model_id(self):
        return self.delegate.model_id

    def _call_once(self, **kwargs):
        self.gate.acquire()
        limited = False
        try:
            with self.lock:
                self.calls += 1
            return self.delegate._call_once(**kwargs)
        except Exception as exc:
            limited = is_rate_limit_error(exc)
            raise
        finally:
            self.gate.release(rate_limited=limited)


def evaluate_session_views(
    session_views: list[SessionView],
    backend: LLMBackend | None = None,
    *,
    l2_backend: LLMBackend | None = None,
    l3_backend: LLMBackend | None = None,
    routing_meta: dict[str, Any] | None = None,
    manifest_sha256: str = "untracked",
    cache: SemanticCache | None = None,
    workers: int = 1,
    max_episodes: int | None = DEFAULT_MAX_EPISODES,
    max_decisions: int | None = None,
    force_full: bool = False,
    sample_salt: str = "default",
    batch_mode: bool = True,
    max_retries: int = 3,
    m_summary: dict | None = None,
    capture_degraded_override: bool | None = None,
    session_weights: dict[str, float] | None = None,
    sampling_meta: dict[str, Any] | None = None,
    continue_on_error: bool = False,
    progress_cb=None,
) -> dict[str, Any]:
    """Finish L2 before drawing any L3 units; keep decision evidence isolated."""
    if (l2_backend or backend) is None or (l3_backend or backend) is None:
        raise ValueError("Provide both evaluation backends")
    if max_episodes is not None and max_decisions is not None:
        raise ValueError("Specify only one of max_episodes and max_decisions")
    if max_decisions is not None and max_decisions <= 0:
        raise ValueError("max_decisions must be positive")
    start = time.monotonic()
    gate = AdaptiveConcurrencyGate(max(1, workers))
    l2 = _MeteredBackend(l2_backend or backend, gate)
    l3 = _MeteredBackend(l3_backend or backend, gate)
    meta = dict(sampling_meta or {})
    meta.setdefault("sampling_design_version", SAMPLING_DESIGN_VERSION)
    meta.setdefault("sampled_sessions", len(session_views))
    meta.setdefault("filtered_run", False)
    completed = {}
    pending = []
    failures = []
    for view in session_views:
        hit = get_cached_l2(view, l2, manifest_sha256=manifest_sha256, cache=cache)
        if hit is None:
            pending.append(view)
        else:
            completed[view.target_key] = hit
    units = pack_l2_work_units(pending) if batch_mode else [[v] for v in sorted(pending, key=lambda v: -len(v.turns))]
    options = dict(manifest_sha256=manifest_sha256, cache=cache, max_retries=max_retries)
    batch_fallbacks = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        jobs = {pool.submit(segment_sessions_batch, unit, l2, **options): unit for unit in units}
        for job in as_completed(jobs):
            unit = jobs[job]
            try:
                records, _, fallback = job.result()
                completed.update(records)
                batch_fallbacks += int(fallback)
            except Exception as exc:
                if not continue_on_error:
                    raise
                # A batch can fail for just one session; preserve successful siblings.
                for view in unit:
                    error = exc
                    if len(unit) > 1:
                        try:
                            completed[view.target_key] = segment_session(view, l2, **options)
                            continue
                        except Exception as single_error:
                            error = single_error
                    failures.append({"stage": "l2", "session_key": view.session_key, "error": redact_text(str(error))})
            if progress_cb:
                progress_cb(len(completed) + len(failures), len(session_views), "[L2]")

        pairs = [(v, {**completed[v.target_key], "session_inclusion_probability":
                      1.0 / session_weights[v.target_key] if session_weights is not None else 1.0})
                 for v in session_views if v.target_key in completed]
        if force_full or max_episodes is not None:
            plan = plan_episode_sample(pairs, max_episodes=max_episodes, salt=sample_salt,
                                       force_full=force_full, session_weights=session_weights)
            selected = [(v, ep, None) for v, rec in pairs for ep in rec["episodes"]
                        if ep["ep_uid"] in plan.selected_ids]
        else:
            limit = DEFAULT_MAX_DECISIONS if max_decisions is None else max_decisions
            plan = plan_decision_sample(pairs, max_decisions=limit, salt=sample_salt, session_weights=session_weights)
            selected = [(v, ep, cutoff) for v, rec in pairs for ep in rec["episodes"]
                        for cutoff in sorted(plan.selected_points.get(ep["ep_uid"], ()))]
        meta["episodes"] = plan.metadata
        meta["weighted"] = bool(meta.get("session_weighted") or plan.metadata["weighted"])
        jobs = {}
        selected_by_session = {v.target_key: [] for v, _ in pairs}
        for view, ep, cutoff in selected:
            if cutoff is None:
                uid = ep["ep_uid"]
                job = pool.submit(judge_episode, view, ep, l3, **options)
            else:
                uid = decision_point_id(ep["ep_uid"], cutoff)
                job = pool.submit(judge_decision_point, view, ep, cutoff, l3, **options)
            jobs[job] = (view, ep, cutoff, uid)
            selected_by_session[view.target_key].append(uid)
        judged = {}
        failed_episodes = []
        for job in as_completed(jobs):
            view, ep, cutoff, uid = jobs[job]
            try:
                first_weight = session_weights[view.target_key] if session_weights is not None else 1.0
                joint_weight = plan.episode_weights[uid]
                judged[uid] = {**job.result(), "inclusion_weight": joint_weight,
                               "session_inclusion_probability": 1 / first_weight,
                               "conditional_inclusion_probability": first_weight / joint_weight}
            except Exception as exc:
                if not continue_on_error:
                    raise
                failure = {"ep_uid": uid, "session_key": view.session_key, "error": redact_text(str(exc))}
                if cutoff is not None:
                    failure.update(source_ep_uid=ep["ep_uid"], decision_cutoff=cutoff)
                failed_episodes.append(failure)
            if progress_cb:
                progress_cb(len(judged) + len(failed_episodes), len(selected), "[L3]")

    l2_list = [record for _, record in pairs]
    l3_list = [{
        "session_key": v.session_key, "source_blind_spots": v.source_blind_spots,
        "snapshot_manifest_sha256": manifest_sha256, "l3_rubric_version": L3_RUBRIC_VERSION,
        "episodes": [judged[uid] for uid in selected_by_session[v.target_key] if uid in judged],
    } for v, _ in pairs]
    meta["completed_sessions"] = len(pairs)
    meta["episodes"]["completed_episodes"] = len(judged)
    affected = {tuple(f["session_key"]) for f in failures + failed_episodes}
    affected.update(tuple(rec["session_key"]) for rec in l2_list
                    if any(ep.get("evidence_status") == "unscorable_input_limit" for ep in rec["episodes"]))
    execution = {
        "affected_sessions": len(affected), "gap_ratio": len(affected) / len(session_views) if session_views else 0.0,
        "l3_execution_gap_ratio": len(failed_episodes) / len(selected) if selected else 0.0,
        "l2_requested_sessions": len(session_views), "l2_completed_sessions": len(pairs),
        "l2_failed_sessions": len(failures), "l2_failure_ratio": len(failures) / len(session_views) if session_views else 0.0,
        "l3_selected_episodes": len(selected),
        "l3_completed_episodes": len(judged), "l3_failed_episodes": len(failed_episodes),
    }
    report = aggregate_scores(
        l2_list, l3_list, manifest_sha256=manifest_sha256, judge_model=l3.model_id,
        l2_model=next((rec["judge_model"] for rec in l2_list if rec.get("judge_model")), l2.model_id),
        l3_model=next((ep["judge_model"] for ep in judged.values()), l3.model_id),
        routing_meta=routing_meta, capture_degraded_override=capture_degraded_override,
        m_summary=m_summary, episode_weights=plan.episode_weights, sampling_meta=meta, execution_meta=execution,
    )
    report["failed_sessions"] = failures
    report["failed_episodes"] = failed_episodes
    report["execution_status"] = "partial" if (failures or failed_episodes or report["coverage"]["input_limit_turns"]) else "completed"
    report["performance"] = {
        "batch_mode": batch_mode, "l2_work_units": len(pending), "l2_llm_calls": l2.calls,
        "l2_batch_fallbacks": batch_fallbacks, "l3_work_units": len(selected), "l3_llm_calls": l3.calls,
        "l3_batch_fallbacks": 0, "concurrency": gate.stats(), "wall_seconds": round(time.monotonic()-start, 2),
    }
    report = redact_data(report)
    return {"l2_sessions": redact_data(l2_list), "l3_sessions": redact_data(l3_list), "score_report": report,
            "profile_markdown": render_profile_markdown(report), "failed_sessions": report["failed_sessions"],
            "failed_episodes": report["failed_episodes"]}


def evaluate_snapshot(
    snapshot_dir: Path | str,
    output_dir: Path | str,
    backend: LLMBackend | None = None,
    *,
    l2_backend: LLMBackend | None = None,
    l3_backend: LLMBackend | None = None,
    routing_meta: dict[str, Any] | None = None,
    session_ids: set[str] | None = None,
    clients: set[str] | None = None,
    limit: int | None = None,
    max_sessions: int | None = DEFAULT_MAX_SESSIONS,
    max_episodes: int | None = DEFAULT_MAX_EPISODES,
    max_decisions: int | None = None,
    force_full: bool = False,
    stratified_sample: int | None = None,
    sample_seed: int = 20261127,
    workers: int = 12,
    batch_mode: bool = True,
    cache_path: Path | str | None = None,
    max_retries: int = 3,
    continue_on_error: bool = False,
    progress_cb=None,
) -> dict[str, Any]:
    """Run the two sampling stages from a persisted, full local snapshot."""
    snap = Path(snapshot_dir)
    out = Path(output_dir)
    if redact_text(str(out.resolve())) != str(out.resolve()):
        raise ValueError("Choose an evaluation output path without credential-like text.")
    out.mkdir(parents=True, exist_ok=True)
    all_sessions, raw_telemetry, manifest_sha = load_snapshot_sessions(snap)

    card_path = snap / "card_summary.json"
    card_summary = redact_data(json.loads(card_path.read_text(encoding="utf-8"))) if card_path.is_file() else {}

    filtered = []
    for s in all_sessions:
        if clients and s["client"] not in clients:
            continue
        if session_ids and s["session_id"] not in session_ids and f"{s['client']}:{s['session_id']}" not in session_ids:
            continue
        filtered.append(s)

    if force_full and stratified_sample is not None:
        raise ValueError("--full and --sample-stratified are mutually exclusive")
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit must be nonnegative")
        filtered = filtered[:limit]

    if stratified_sample is not None:
        eff_max: int | None = stratified_sample
        eff_salt = str(sample_seed)
        eff_full = False
    elif force_full:
        eff_max = None
        eff_salt = str(sample_seed)
        eff_full = True
    else:
        eff_max = max_sessions
        eff_salt = str(sample_seed)
        eff_full = False

    plan = plan_semantic_sample(
        filtered,
        max_sessions=eff_max,
        salt=eff_salt,
        force_full=eff_full,
    )
    selected = plan.selected_sessions
    session_weights = plan.session_weights
    sampling_meta = dict(plan.metadata)
    sampling_meta["filtered_run"] = clients is not None or session_ids is not None or limit is not None
    sampling_meta["total_snapshot_sessions"] = len(all_sessions)
    sampling_meta["full_snapshot_gap_stats"] = compute_snapshot_gap_stats(all_sessions)
    if limit is not None:
        sampling_meta["limit_applied"] = limit

    # Preserve true full-snapshot capture degradation detection even after excluding metadata-only shells.
    full_gap_ratio = (sampling_meta.get("full_snapshot_gap_stats") or {}).get("gap_ratio", 0.0)
    capture_degraded_override = full_gap_ratio > CAPTURE_DEGRADED_GAP_RATIO

    evidence = SnapshotEvidence(snap)
    owners = index_session_turns(all_sessions)
    views = [
        build_session_view(
            all_sessions,
            s,
            owners_by_event=owners, evidence=evidence,
            d5_context=_extract_d5_session_context(raw_telemetry, s["client"], s["session_id"]),
        )
        for s in selected
    ]

    # load_snapshot_sessions verified this exact canonical input and telemetry.
    for view in views:
        view.verified_snapshot_sha256 = manifest_sha

    cache_file = Path(cache_path) if cache_path else (out / "semantic_cache.sqlite")
    with SemanticCache(cache_file) as cache:
        bundle = evaluate_session_views(
            views,
            backend,
            l2_backend=l2_backend,
            l3_backend=l3_backend,
            routing_meta=routing_meta,
            manifest_sha256=manifest_sha,
            cache=cache,
            workers=workers, max_episodes=max_episodes, max_decisions=max_decisions,
            force_full=force_full, sample_salt=eff_salt,
            batch_mode=batch_mode,
            max_retries=max_retries,
            m_summary=card_summary,
            capture_degraded_override=capture_degraded_override,
            session_weights=session_weights,
            sampling_meta=sampling_meta,
            continue_on_error=continue_on_error,
            progress_cb=progress_cb,
        )

    _atomic_write_text(
        out / "l2_episodes.jsonl",
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in bundle["l2_sessions"]),
    )
    _atomic_write_text(
        out / "l3_judgements.jsonl",
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in bundle["l3_sessions"]),
    )
    _atomic_write_text(
        out / "score_report.json",
        json.dumps(bundle["score_report"], ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    _atomic_write_text(out / "profile_v1.md", bundle["profile_markdown"])
    return bundle
