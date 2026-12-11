#!/usr/bin/env python3
"""CLI for the Host-Native Concurrent Subagent Bridge (Phase 3 / L4).

Subcommands:
  preflight             Check L1 snapshot readiness (low-log / web-only / capture-degraded) & tracks
  export-canary         Check canary cache or export 20-case synthetic canary prompts for host subagents
  score-canary          Score host-subagent synthetic canary outputs and update persistent SQLite cache
  export-l2             Export cache-aware L2 windows in bounded worker packets
  import-l2-export-l3   Validate L2 outputs (exit 2 w/ retry shards on error) and export bounded packets of isolated L3 decision items
  import-l3-score       Validate L3 outputs (exit 2 w/ retry shards on error), score, build submission & optional HTML
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.cli_diagnostics import RedactingArgumentParser, run_cli
from pipeline.redaction import redact_data, redact_text
from semantic.canary import DEFAULT_CANARY_CACHE_PATH
from semantic.sampler import DEFAULT_MAX_DECISIONS, DEFAULT_MAX_SESSIONS
from semantic.subagent_bridge import (
    DEFAULT_MAX_ITEMS_PER_SHARD,
    DEFAULT_SOFT_MAX_BYTES,
    DEFAULT_TARGET_WORKERS,
    export_canary_pack,
    export_l2_shards,
    import_l2_and_export_l3,
    import_l3_and_score,
    preflight_snapshot,
    score_canary_pack,
)


def main(argv: list[str] | None = None) -> int:
    parser = RedactingArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--snapshot", type=Path, required=True)
    p_pre.add_argument("--output", type=Path)

    p_ec = sub.add_parser("export-canary")
    p_ec.add_argument("--output", type=Path, required=True)
    p_ec.add_argument("--judge-model", required=True)
    p_ec.add_argument("--canary-cache", type=Path, default=DEFAULT_CANARY_CACHE_PATH)
    p_ec.add_argument("--no-cache", action="store_true")

    p_sc = sub.add_parser("score-canary")
    p_sc.add_argument("--output", type=Path, required=True)
    p_sc.add_argument("--judge-model", required=True)
    p_sc.add_argument("--canary-cache", type=Path, default=DEFAULT_CANARY_CACHE_PATH)
    p_sc.add_argument("--no-cache", action="store_true")

    p_l2 = sub.add_parser("export-l2")
    p_l2.add_argument("--snapshot", type=Path, required=True)
    p_l2.add_argument("--output", type=Path, required=True)
    p_l2.add_argument("--judge-model", required=True)
    p_l2.add_argument("--workers", type=int, default=DEFAULT_TARGET_WORKERS)
    p_l2.add_argument("--soft-max-bytes", type=int, default=DEFAULT_SOFT_MAX_BYTES)
    p_l2.add_argument("--max-items-per-shard", type=int, default=DEFAULT_MAX_ITEMS_PER_SHARD,
                      help="Cap on work items per GUI packet; L2 groups only eligible short sessions, up to 3; 1 isolates each item")
    p_l2.add_argument("--cache", type=Path)
    p_l2.add_argument("--session-id", action="append", default=[])
    p_l2.add_argument("--client", action="append", default=[])
    p_l2.add_argument("--limit", type=int)
    p_l2.add_argument("--max-sessions", type=int, default=DEFAULT_MAX_SESSIONS)
    l3_sample = p_l2.add_mutually_exclusive_group()
    l3_sample.add_argument("--max-decisions", type=int,
                           help=f"Limit eligible L3 decision points (default: {DEFAULT_MAX_DECISIONS})")
    l3_sample.add_argument("--max-episodes", type=int, help="Use work-arc sampling with this L3 limit")
    p_l2.add_argument("--full", action="store_true", help="Use all readable sessions and judge all eligible work arcs")
    p_l2.add_argument("--sample-stratified", type=int)
    p_l2.add_argument("--seed", type=int, default=20261127)

    p_l3 = sub.add_parser("import-l2-export-l3")
    p_l3.add_argument("--snapshot", type=Path, required=True)
    p_l3.add_argument("--output", type=Path, required=True)
    p_l3.add_argument("--judge-model", required=True)
    p_l3.add_argument("--l3-judge-model")
    p_l3.add_argument("--workers", type=int, default=DEFAULT_TARGET_WORKERS)
    p_l3.add_argument("--soft-max-bytes", type=int, help="Override the soft byte limit inherited from L2")
    p_l3.add_argument("--max-items-per-shard", type=int, help="Override the GUI item limit inherited from L2")
    p_l3.add_argument("--allow-partial", action="store_true")

    p_sc3 = sub.add_parser("import-l3-score")
    p_sc3.add_argument("--snapshot", type=Path, required=True)
    p_sc3.add_argument("--output", type=Path, required=True)
    p_sc3.add_argument("--judge-model")
    p_sc3.add_argument("--host-harness", default="gui_agent")
    p_sc3.add_argument("--execution-mode", default="host_subagent")
    p_sc3.add_argument("--allow-partial", action="store_true")
    p_sc3.add_argument("--build-html", action="store_true", help="Also generate shareable self-contained HTML report")
    p_sc3.add_argument("--no-install-id", action="store_true", help="Omit the anonymous installation deduplication hash")

    args = parser.parse_args(argv)

    if args.cmd == "preflight":
        res = preflight_snapshot(args.snapshot, output_dir=args.output)
        print(json.dumps(redact_data(res), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "export-canary":
        res = export_canary_pack(
            args.output,
            judge_model=args.judge_model,
            canary_cache_path=None if args.no_cache else args.canary_cache,
        )
        print(json.dumps(redact_data(res), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "score-canary":
        res = score_canary_pack(
            args.output,
            judge_model=args.judge_model,
            canary_cache_path=None if args.no_cache else args.canary_cache,
        )
        compact = {k: v for k, v in res.items() if k not in ("l2_canary", "l3_canary")}
        compact["l2"] = {
            k: res["l2_canary"].get(k)
            for k in ("passed", "stage_accuracy", "event_recall", "forbidden_failures", "valid_cases", "total_cases")
        }
        compact["l3"] = {
            k: res["l3_canary"].get(k)
            for k in ("passed", "verdict_agreement", "leniency_bias", "guard_failures", "valid_cases", "total_cases")
        }
        print(json.dumps(redact_data(compact), ensure_ascii=False, indent=2))
        return 0 if res["passed"] else 1

    if args.cmd == "export-l2":
        manifest = export_l2_shards(
            args.snapshot,
            args.output,
            judge_model=args.judge_model,
            target_workers=args.workers,
            soft_max_bytes=args.soft_max_bytes,
            max_items_per_shard=args.max_items_per_shard,
            cache_path=args.cache,
            session_ids=set(args.session_id) or None,
            clients=set(args.client) or None,
            limit=args.limit,
            max_sessions=args.max_sessions,
            max_episodes=args.max_episodes,
            max_decisions=args.max_decisions,
            force_full=args.full,
            stratified_sample=args.sample_stratified,
            sample_seed=args.seed,
        )
        compact = {k: v for k, v in manifest.items() if k not in ("session_meta", "session_weights")}
        print(json.dumps(redact_data(compact), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "import-l2-export-l3":
        res = import_l2_and_export_l3(
            args.snapshot,
            args.output,
            judge_model=args.judge_model,
            l3_judge_model=args.l3_judge_model,
            target_workers=args.workers,
            soft_max_bytes=args.soft_max_bytes,
            max_items_per_shard=args.max_items_per_shard,
            allow_partial=args.allow_partial,
        )
        compact = {k: v for k, v in res.items() if k not in ("ep_meta", "episode_weights")}
        print(json.dumps(redact_data(compact), ensure_ascii=False, indent=2))
        return 2 if res.get("status") == "needs_retry" else 0

    if args.cmd == "import-l3-score":
        res = import_l3_and_score(
            args.snapshot,
            args.output,
            judge_model=args.judge_model,
            host_harness=args.host_harness,
            execution_mode=args.execution_mode,
            allow_partial=args.allow_partial,
            install_id_enabled=not args.no_install_id,
        )
        if res.get("status") == "needs_retry":
            print(json.dumps(redact_data(res), ensure_ascii=False, indent=2))
            return 2

        if args.build_html:
            html_out = args.output / "else-human-bench-report.html"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "scripts" / "build_report.py"),
                    "--eval-dir",
                    str(args.output),
                    "--snapshot",
                    str(args.snapshot),
                    "--html-out",
                    str(html_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                res["html_report_path"] = str(html_out)
            else:
                res["html_report_error"] = redact_text((proc.stderr or proc.stdout).strip())[:300]

        print(json.dumps(redact_data(res), ensure_ascii=False, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
