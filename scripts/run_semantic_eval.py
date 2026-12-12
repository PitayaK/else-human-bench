#!/usr/bin/env python3
"""Run two-stage semantic evaluation on an L1 snapshot."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.cli_diagnostics import RedactingArgumentParser, run_cli
from pipeline.redaction import redact_data, redact_text
from semantic.canary import DEFAULT_CANARY_CACHE_PATH
from semantic.model_router import resolve_routed_backends
from semantic.pipeline import evaluate_snapshot
from semantic.sampler import DEFAULT_MAX_DECISIONS, DEFAULT_MAX_SESSIONS
from semantic.scoring import coverage_credit_description, dimension_credit_description
from semantic.submission import build_and_save_submission, render_submission_preview


def main(argv: list[str] | None = None) -> int:
    parser = RedactingArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="Directory containing canonical_sessions.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for L2/L3/Score artifacts")
    parser.add_argument(
        "--backend",
        choices=("auto", "codex_cli", "claude_cli", "openai_http", "anthropic_http"),
        default="auto",
        help="LLM backend (default: auto-detect host coding-plan CLI without silently using paid API keys)",
    )
    parser.add_argument("--model", help="Explicit model identifier for both L2 and L3 (overrides auto-routing)")
    parser.add_argument(
        "--codex-judge-only", action="store_true",
        help="Experimental Codex subscription profile with short worker instructions and no shell or web search",
    )
    parser.add_argument("--l2-model", help="Explicit model identifier for L2 segmentation only")
    parser.add_argument("--l3-model", help="Explicit model identifier for L3 judging only")
    parser.add_argument("--reasoning-effort", help="Explicit reasoning effort override (defaults to profile tier)")
    parser.add_argument("--base-url", help="Custom base URL for HTTP API backends")
    parser.add_argument(
        "--allow-paid-api",
        action="store_true",
        help="Allow `auto` mode to fall back to OPENAI_API_KEY / ANTHROPIC_API_KEY if no local coding-plan CLI exists",
    )
    parser.add_argument(
        "--skip-canary",
        action="store_true",
        help="Skip silent synthetic micro-canary calibration (marks calibration_status=skipped)",
    )
    parser.add_argument(
        "--canary-cache",
        type=Path,
        default=DEFAULT_CANARY_CACHE_PATH,
        help="Path to persistent SQLite cache for micro-canary calibration results",
    )
    parser.add_argument("--session-id", action="append", default=[], help="Restrict to specific session_id (repeatable)")
    parser.add_argument("--client", action="append", default=[], help="Restrict to specific client (repeatable)")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N matching sessions")
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=DEFAULT_MAX_SESSIONS,
        help=f"Max scorable L2 sessions, stratified by month and depth (default: {DEFAULT_MAX_SESSIONS}; L1/M always 100%% full)",
    )
    caps = parser.add_mutually_exclusive_group()
    caps.add_argument(
        "--max-decisions", type=int,
        help=f"Limit eligible L3 decision points (default: {DEFAULT_MAX_DECISIONS})",
    )
    caps.add_argument(
        "--max-episodes", type=int,
        help="Use legacy L3 work-arc sampling with this limit",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Evaluate all readable sessions and all eligible episodes",
    )
    parser.add_argument(
        "--sample-stratified",
        type=int,
        help="Explicitly sample N scorable sessions stratified by month and depth (overrides --max-sessions)",
    )
    parser.add_argument("--seed", type=int, default=20261127, help="Reproducible seed for both stratified draws")
    parser.add_argument("--workers", type=int, default=12, help="Max adaptive concurrent workers (default: 12)")
    parser.add_argument(
        "--batch", action=argparse.BooleanOptionalAction, default=True,
        help="Batch eligible short L2 sessions (default: on); L3 decisions remain isolated",
    )
    parser.add_argument("--cache", type=Path, help="Path to SQLite checkpoint cache (defaults to <output>/semantic_cache.sqlite)")
    parser.add_argument("--max-retries", type=int, default=3, help="Max attempts per request including the first (calibration capped at 2)")
    parser.add_argument("--continue-on-error", action="store_true", help="Record per-session failures without aborting batch")
    parser.add_argument(
        "--no-submission",
        action="store_true",
        help="Skip generating privacy-audited anonymous_submission.json",
    )
    parser.add_argument("--no-install-id", action="store_true", help="Omit the anonymous installation deduplication hash")
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.max_retries < 1 or args.workers < 1:
        parser.error("--max-retries and --workers must be positive")
    if (
        args.max_sessions < 1
        or (args.max_episodes is not None and args.max_episodes < 1)
        or (args.max_decisions is not None and args.max_decisions < 1)
        or (args.sample_stratified is not None and args.sample_stratified < 1)
    ):
        parser.error("sampling limits must be positive")
    if args.full and args.sample_stratified is not None:
        parser.error("--full cannot be combined with --sample-stratified")

    decision = resolve_routed_backends(
        backend=args.backend,
        model=args.model,
        l2_model=args.l2_model,
        l3_model=args.l3_model,
        reasoning_effort=args.reasoning_effort,
        base_url=args.base_url,
        allow_paid_api=args.allow_paid_api,
        skip_canary=args.skip_canary,
        canary_cache_path=args.canary_cache,
        canary_workers=args.workers,
        canary_max_retries=min(2, args.max_retries),
        codex_judge_only=args.codex_judge_only,
    )
    routing_meta = redact_data(decision.to_dict())
    if decision.host_harness == "codex_cli":
        routing_meta["codex_worker_profile"] = "judge_only" if args.codex_judge_only else "default"
    exec_mode = "explicit_api" if decision.host_harness in ("openai_http", "anthropic_http") else "local_cli"
    routing_meta["execution_mode"] = exec_mode
    print(
        f"[router] host={decision.host_harness} ({decision.detection_reason}) | "
        f"L2={routing_meta['l2_model']} | L3={routing_meta['l3_model']} | "
        f"calibration={decision.calibration_status}",
        flush=True,
    )

    def _progress(done: int, total: int, key: str) -> None:
        print(f"[{done}/{total}] evaluated {redact_text(key)}", flush=True)

    bundle = evaluate_snapshot(
        args.snapshot,
        args.output,
        l2_backend=decision.l2_backend,
        l3_backend=decision.l3_backend,
        routing_meta=routing_meta,
        session_ids=set(args.session_id) or None,
        clients=set(args.client) or None,
        limit=args.limit,
        max_sessions=args.max_sessions,
        max_episodes=args.max_episodes,
        max_decisions=args.max_decisions,
        force_full=args.full,
        stratified_sample=args.sample_stratified,
        sample_seed=args.seed,
        workers=args.workers,
        batch_mode=args.batch,
        cache_path=args.cache,
        max_retries=args.max_retries,
        continue_on_error=args.continue_on_error,
        progress_cb=_progress,
    )
    report = bundle["score_report"]
    comp = report["composite"]
    perf = report.get("performance") or {}
    final_label = f"{comp['final_score_pct']}%" if comp["final_score_pct"] is not None else comp["graduation_status"]
    print(
        f"Done ({report['coverage']['sessions_evaluated']} sessions, N={comp['total_valid_checks']} valid checks, "
        f"result={final_label}, "
        f"calls=L2:{perf.get('l2_llm_calls', '?')}+L3:{perf.get('l3_llm_calls', '?')}, "
        f"wall={perf.get('wall_seconds', '?')}s) → {redact_text(str(args.output / 'profile_v1.md'))}"
    )
    usage = perf.get("token_usage") or {}
    if usage.get("combined"):
        total = usage["combined"]
        observed = total["observed_tokens"]["total_tokens"]
        count = total["observations"]["total_tokens"]
        print(
            f"[usage] observed token subtotal={observed if observed is not None else 'unknown'} "
            f"({count}/{total['attempts']} attempts with totals, "
            f"including {(usage.get('canary') or {}).get('attempts', 'unknown')} calibration attempts). "
            "Native token counts do not measure subscription quota."
        )
    if not args.no_submission:
        sub_payload, sub_path = build_and_save_submission(
            args.output,
            snapshot_dir=args.snapshot,
            execution_mode=exec_mode,
            host_harness=decision.host_harness,
            install_id_enabled=not args.no_install_id,
        )
        print("\n" + render_submission_preview(sub_payload, file_path=sub_path))
    elif comp["final_score_pct"] is not None:
        print(coverage_credit_description(report))
        for dim, stats in report["dimensions"].items():
            note = dimension_credit_description(stats, report.get("scoring_version"))
            if note:
                print(f"{dim} {stats['display']}，{note}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
