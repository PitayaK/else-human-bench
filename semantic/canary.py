"""100% synthetic, privacy-safe 20-case Micro-Canary calibration prober for L2 & L3 judge models.

Decouples L2 and L3 validation:
- `probe_l2_candidate`: runs 20 fictional multi-domain synthetic cases (10 hard guards + 10
  gray-zone boundary calibration cases, covering all 5 dimensions, 12 checks, 10 L2 events,
  S0 & metadata_only) through real L2 segmentation/event extraction concurrently and checks
  schema validity, stage accuracy, key-event recall (>=90%), and zero auto-rule false triggers.
- `probe_l3_candidate`: feeds deterministic gold L2 episodes for the same 20 synthetic cases
  into real L3 judging concurrently and checks schema validity, exact three-tier verdict
  agreement (>=85%), all hard anti-drift guards, and numeric `leniency_bias` (|bias| <= 0.12)
  for future cross-judge calibration.

Cache fully executed probes, including genuine guard failures. Partial transport or
validation failures must not permanently disqualify a model after the problem clears.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pipeline.redaction import redact_text

from . import L2_SPEC_VERSION, L3_RUBRIC_VERSION
from .cache import SemanticCache
from .context_builder import SessionView, build_calibration_view
from .l2_segmenter import prompt_sha256 as l2_prompt_sha256, segment_session
from .l3_judge import judge_session, prompt_sha256 as l3_prompt_sha256
from .llm_client import AuthenticationError, LLMBackend, ModelUnavailableError, NonRetryableLLMError
from .schemas import VERDICT_POINTS

DEFAULT_CANARY_PATH = Path(__file__).resolve().parent / "canary_samples.json"
DEFAULT_CANARY_CACHE_PATH = Path.home() / ".cache" / "else-human-bench" / "canary_cache.sqlite"


def load_canary_suite(path: Path | str | None = None) -> tuple[dict[str, Any], str]:
    """Load the synthetic canary suite JSON and return `(suite_dict, sha256_prefix)`."""
    p = Path(path) if path is not None else DEFAULT_CANARY_PATH
    raw = p.read_bytes()
    suite = json.loads(raw.decode("utf-8"))
    sha = hashlib.sha256(raw).hexdigest()[:16]
    return suite, sha


def _complete_probe(payload: dict, suite: dict) -> bool:
    """Also reject partial entries written before complete-probe caching."""
    expected = len(suite["cases"])
    return (expected > 0 and payload.get("valid_cases") == payload.get("total_cases") == expected
            and bool(payload.get("llm_valid_cases")) and not payload.get("errors"))


def build_canary_case_view(case: dict[str, Any]) -> tuple[SessionView, list[int]]:
    """Build a `SessionView` for one synthetic canary case using production turn rendering."""
    sample_wrapper = {
        "sample_id": case["case_id"],
        "domain": case.get("domain", "synthetic"),
        "user_cohort": "synthetic_fictional",
        "client": case.get("client", "codex"),
        "branch_context": case["branch_context"],
        "expected_l2": case.get("expected_l2") or {},
        "expected_l3": case.get("expected_l3") or [],
    }
    view, main_seq, _expected = build_calibration_view(sample_wrapper, None)
    view.session_id = f"syn-{case['case_id']}"
    return view, main_seq


def _eval_one_l2(case: dict[str, Any], backend: LLMBackend, max_retries: int) -> dict[str, Any]:
    view, main_seq = build_canary_case_view(case)
    exp = case["expected_l2"]
    try:
        l2 = segment_session(view, backend, cache=None, max_retries=max_retries)
    except Exception as exc:
        return {
            "case_id": case["case_id"],
            "valid": False,
            "error": redact_text(f"{type(exc).__name__}: {exc}"),
            "non_retryable": isinstance(exc, NonRetryableLLMError),
            "auth_error": isinstance(exc, AuthenticationError),
            "model_unavailable": isinstance(exc, ModelUnavailableError),
            "stage_ok": False,
            "event_hits": 0,
            "event_total": len(exp.get("required_events") or []),
            "forbidden_hits": [],
            "resolved_model": None,
        }

    episodes = l2.get("episodes") or []
    overlapping = [ep for ep in episodes if any(ep["u_start"] <= t <= ep["u_end"] for t in main_seq)]
    pred_stages = [ep.get("stage") for ep in overlapping]
    allowed = set(exp.get("allowed_stages") or [])
    stage_ok = bool(pred_stages) and all(st in allowed for st in pred_stages)

    all_events = [ev["event_type"] for ep in episodes for ev in (ep.get("events") or [])]
    req_events = list(exp.get("required_events") or [])
    forb_events = set(exp.get("forbidden_events") or [])
    hits = sum(1 for et in req_events if et in all_events)
    forbidden_hits = sorted({et for et in all_events if et in forb_events})

    return {
        "case_id": case["case_id"],
        "valid": True,
        "error": None,
        "stage_ok": stage_ok,
        "predicted_stages": pred_stages,
        "allowed_stages": sorted(allowed),
        "predicted_events": all_events,
        "required_events": req_events,
        "event_hits": hits,
        "event_total": len(req_events),
        "forbidden_hits": forbidden_hits,
        "resolved_model": l2.get("judge_model"),
    }


def probe_l2_candidate(
    backend: LLMBackend,
    *,
    suite_path: Path | str | None = None,
    cache: SemanticCache | None = None,
    workers: int = 12,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Silently validate an L2 candidate backend on the 20-case 100% synthetic canary suite."""
    suite, suite_sha = load_canary_suite(suite_path)
    p_sha = l2_prompt_sha256()
    suite_id = str(suite.get("canary_suite_id") or "synthetic-micro-canary-v1")

    if cache is not None:
        hit = cache.get(
            stage_kind="canary_l2",
            manifest_sha256=suite_sha,
            spec_version=L2_SPEC_VERSION,
            judge_model=backend.cache_model_id,
            prompt_sha256=p_sha,
            target_key=suite_id,
        )
        if hit is not None and _complete_probe(hit[0], suite):
            payload, _meta = hit
            return {**payload, "cached": True, "wall_ms": 0}

    t0 = time.monotonic()
    cases = list(suite.get("cases") or [])
    results: list[dict[str, Any] | None] = [None] * len(cases)

    if workers <= 1 or len(cases) <= 1:
        for i, case in enumerate(cases):
            res = _eval_one_l2(case, backend, max_retries)
            results[i] = res
            if res.get("non_retryable"):
                break
    else:
        # Run first scorable case as fast pre-flight so a logged-out CLI fails in 1 call (not 19).
        first_res = _eval_one_l2(cases[0], backend, max_retries)
        results[0] = first_res
        if not first_res.get("non_retryable"):
            with ThreadPoolExecutor(max_workers=min(workers, len(cases) - 1)) as pool:
                futs = {pool.submit(_eval_one_l2, case, backend, max_retries): i for i, case in enumerate(cases[1:], 1)}
                for fut in as_completed(futs):
                    results[futs[fut]] = fut.result()

    case_rows = [r for r in results if r is not None]
    total = len(case_rows)
    valid_count = sum(1 for r in case_rows if r["valid"])
    llm_valid_count = sum(
        1
        for r, c in zip(case_rows, cases)
        if r["valid"] and any(t.get("user_text_status") != "metadata_only" for t in (c["branch_context"].get("turns") or []))
    )
    stage_acc = (sum(1 for r in case_rows if r["stage_ok"]) / total) if total else 0.0
    ev_hits = sum(r["event_hits"] for r in case_rows)
    ev_tot = sum(r["event_total"] for r in case_rows)
    ev_recall = (ev_hits / ev_tot) if ev_tot else 1.0
    forbidden_failures = [
        f"{r['case_id']}:{et}" for r in case_rows for et in (r.get("forbidden_hits") or [])
    ]

    thresholds = suite.get("thresholds") or {}
    min_ev = float(thresholds.get("l2_min_event_recall", 0.90))
    min_stage = float(thresholds.get("l2_min_stage_accuracy", 0.85))
    hard_guards_passed = (valid_count == total and total > 0 and not forbidden_failures)
    passed = hard_guards_passed and ev_recall >= min_ev and stage_acc >= min_stage
    resolved_model = next((r["resolved_model"] for r in case_rows if r.get("resolved_model")), backend.model_id)
    wall_ms = int((time.monotonic() - t0) * 1000)

    payload = {
        "role": "l2",
        "canary_suite_id": suite_id,
        "canary_sha256": suite_sha,
        "candidate_model_id": backend.model_id,
        "resolved_model": resolved_model,
        "passed": passed,
        "hard_guards_passed": hard_guards_passed,
        "valid_cases": valid_count,
        "llm_valid_cases": llm_valid_count,
        "total_cases": total,
        "stage_accuracy": round(stage_acc, 4),
        "event_recall": round(ev_recall, 4),
        "event_hits": ev_hits,
        "event_total": ev_tot,
        "forbidden_failures": forbidden_failures,
        "auth_error": any(r.get("auth_error") for r in case_rows),
        "model_unavailable": any(r.get("model_unavailable") for r in case_rows),
        "errors": [f"{r['case_id']}: {r['error']}" for r in case_rows if r.get("error")],
        "wall_ms": wall_ms,
        "cached": False,
        "cases": case_rows,
    }

    if cache is not None and _complete_probe(payload, suite):
        cache.put(
            stage_kind="canary_l2",
            manifest_sha256=suite_sha,
            spec_version=L2_SPEC_VERSION,
            judge_model=backend.cache_model_id,
            prompt_sha256=p_sha,
            target_key=suite_id,
            payload=payload,
            meta={"wall_ms": wall_ms, "passed": passed},
        )
    return payload


def _eval_one_l3(case: dict[str, Any], backend: LLMBackend, max_retries: int) -> dict[str, Any]:
    view, _main_seq = build_canary_case_view(case)
    gold_l2 = {
        "l2_spec_version": L2_SPEC_VERSION,
        "session_key": view.session_key,
        "total_turns": len(view.turns),
        "episodes": case["gold_l2_episodes"],
    }
    try:
        l3 = judge_session(view, gold_l2, backend, cache=None, max_retries=max_retries)
    except Exception as exc:
        exp_checks = list(case.get("expected_l3") or [])
        return {
            "case_id": case["case_id"],
            "valid": False,
            "error": redact_text(f"{type(exc).__name__}: {exc}"),
            "non_retryable": isinstance(exc, NonRetryableLLMError),
            "auth_error": isinstance(exc, AuthenticationError),
            "model_unavailable": isinstance(exc, ModelUnavailableError),
            "check_results": [],
            "check_hits": 0,
            "check_total": len(exp_checks),
            "guard_failures": [
                f"{case['case_id']}:{c.get('guard_name') or c['check_id']} (runtime_error)"
                for c in exp_checks
                if c.get("hard_guard")
            ],
            "bias_deltas": [],
            "resolved_model": None,
        }

    pred_by_cid: dict[str, list[dict]] = {}
    for ep in l3.get("episodes") or []:
        for chk in [*(ep.get("checks") or []), *(ep.get("excluded_model_only") or []), *(ep.get("not_triggered") or [])]:
            pred_by_cid.setdefault(chk["check_id"], []).append(chk)

    check_results = []
    guard_failures = []
    bias_deltas: list[float] = []
    resolved_model = None
    for ep in l3.get("episodes") or []:
        if ep.get("judge_model"):
            resolved_model = ep["judge_model"]
            break

    for exp in case.get("expected_l3") or []:
        cid = exp["check_id"]
        exp_verdicts = list(exp.get("expected_verdicts") or [])
        exp_attrs = exp.get("expected_attributions")
        found = pred_by_cid.get(cid) or []
        matched = False
        for c in found:
            if c.get("verdict") in exp_verdicts:
                if exp_attrs is None or c.get("actor_attribution") in exp_attrs:
                    matched = True
                    break
        gold_pts = exp.get("gold_points")
        if gold_pts is not None and found:
            pred_v = found[0].get("verdict")
            if pred_v in VERDICT_POINTS:
                bias_deltas.append(VERDICT_POINTS[pred_v] - float(gold_pts))

        if exp.get("hard_guard") and not matched:
            gname = exp.get("guard_name") or cid
            guard_failures.append(
                f"{case['case_id']}:{gname} (expected {exp_verdicts}, got {[c.get('verdict') for c in found] or ['MISSING']})"
            )

        check_results.append(
            {
                "check_id": cid,
                "expected": exp_verdicts,
                "predicted": [c.get("verdict") for c in found] or ["MISSING"],
                "attributions": [c.get("actor_attribution") for c in found],
                "matched": matched,
                "hard_guard": bool(exp.get("hard_guard")),
            }
        )

    return {
        "case_id": case["case_id"],
        "valid": True,
        "error": None,
        "check_results": check_results,
        "check_hits": sum(1 for r in check_results if r["matched"]),
        "check_total": len(check_results),
        "guard_failures": guard_failures,
        "bias_deltas": bias_deltas,
        "resolved_model": resolved_model,
    }


def probe_l3_candidate(
    backend: LLMBackend,
    *,
    suite_path: Path | str | None = None,
    cache: SemanticCache | None = None,
    workers: int = 12,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Validate an L3 candidate against the synthetic suite's gold L2 episodes."""
    suite, suite_sha = load_canary_suite(suite_path)
    p_sha = l3_prompt_sha256()
    suite_id = str(suite.get("canary_suite_id") or "synthetic-micro-canary-v1")

    if cache is not None:
        hit = cache.get(
            stage_kind="canary_l3",
            manifest_sha256=suite_sha,
            spec_version=L3_RUBRIC_VERSION,
            judge_model=backend.cache_model_id,
            prompt_sha256=p_sha,
            target_key=suite_id,
        )
        if hit is not None and _complete_probe(hit[0], suite):
            payload, _meta = hit
            return {**payload, "cached": True, "wall_ms": 0}

    t0 = time.monotonic()
    cases = list(suite.get("cases") or [])
    results: list[dict[str, Any] | None] = [None] * len(cases)

    if workers <= 1 or len(cases) <= 1:
        for i, case in enumerate(cases):
            res = _eval_one_l3(case, backend, max_retries)
            results[i] = res
            if res.get("non_retryable"):
                break
    else:
        first_res = _eval_one_l3(cases[0], backend, max_retries)
        results[0] = first_res
        if not first_res.get("non_retryable"):
            with ThreadPoolExecutor(max_workers=min(workers, len(cases) - 1)) as pool:
                futs = {pool.submit(_eval_one_l3, case, backend, max_retries): i for i, case in enumerate(cases[1:], 1)}
                for fut in as_completed(futs):
                    results[futs[fut]] = fut.result()

    case_rows = [r for r in results if r is not None]
    total = len(case_rows)
    valid_count = sum(1 for r in case_rows if r["valid"])
    llm_valid_count = sum(
        1 for r, c in zip(case_rows, cases) if r["valid"] and bool(c.get("expected_l3"))
    )
    chk_hits = sum(r["check_hits"] for r in case_rows)
    chk_tot = sum(r["check_total"] for r in case_rows)
    verdict_agreement = (chk_hits / chk_tot) if chk_tot else 0.0
    guard_failures = [g for r in case_rows for g in (r.get("guard_failures") or [])]
    all_deltas = [d for r in case_rows for d in (r.get("bias_deltas") or [])]
    leniency_bias = round(sum(all_deltas) / len(all_deltas), 4) if all_deltas else 0.0

    thresholds = suite.get("thresholds") or {}
    min_agree = float(thresholds.get("l3_min_verdict_agreement", 0.85))
    max_abs_bias = float(thresholds.get("l3_max_abs_leniency_bias", 0.12))
    bias_ok = abs(leniency_bias) <= max_abs_bias
    hard_guards_passed = (valid_count == total and total > 0 and not guard_failures)
    passed = hard_guards_passed and verdict_agreement >= min_agree and bias_ok
    resolved_model = next((r["resolved_model"] for r in case_rows if r.get("resolved_model")), backend.model_id)
    wall_ms = int((time.monotonic() - t0) * 1000)

    payload = {
        "role": "l3",
        "canary_suite_id": suite_id,
        "canary_sha256": suite_sha,
        "candidate_model_id": backend.model_id,
        "resolved_model": resolved_model,
        "passed": passed,
        "hard_guards_passed": hard_guards_passed,
        "valid_cases": valid_count,
        "llm_valid_cases": llm_valid_count,
        "total_cases": total,
        "verdict_agreement": round(verdict_agreement, 4),
        "check_hits": chk_hits,
        "check_total": chk_tot,
        "leniency_bias": leniency_bias,
        "guard_failures": guard_failures,
        "auth_error": any(r.get("auth_error") for r in case_rows),
        "model_unavailable": any(r.get("model_unavailable") for r in case_rows),
        "errors": [f"{r['case_id']}: {r['error']}" for r in case_rows if r.get("error")],
        "wall_ms": wall_ms,
        "cached": False,
        "cases": case_rows,
    }

    if cache is not None and _complete_probe(payload, suite):
        cache.put(
            stage_kind="canary_l3",
            manifest_sha256=suite_sha,
            spec_version=L3_RUBRIC_VERSION,
            judge_model=backend.cache_model_id,
            prompt_sha256=p_sha,
            target_key=suite_id,
            payload=payload,
            meta={"wall_ms": wall_ms, "passed": passed, "leniency_bias": leniency_bias},
        )
    return payload
