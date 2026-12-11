"""Native GUI worker dispatch, bound receipts, two-stage sampling and checkpoints."""
from __future__ import annotations

from collections import Counter, deque
from functools import wraps
import hashlib
import json
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from pipeline.file_lock import exclusive_lock
from pipeline.redaction import redact_data, redact_text

from . import L2_SPEC_VERSION, L3_RUBRIC_VERSION
from .cache import SemanticCache
from .canary import (
    DEFAULT_CANARY_CACHE_PATH,
    build_canary_case_view,
    load_canary_suite,
    probe_l2_candidate,
    probe_l3_candidate,
)
from .context_builder import SnapshotEvidence, SessionView, build_session_view, index_session_turns, load_snapshot_sessions
from .l2_segmenter import (
    L2_BATCH_MAX_SESSIONS,
    pack_l2_work_units,
    plan_l2_windows,
    _attach_episode_metadata,
    _render_window_prompt,
    _split_readable_and_gap_runs,
    prompt_sha256 as l2_prompt_sha256,
    stitch_window_episodes,
    valid_l2_episodes,
)
from .l3_judge import (
    _finalize_episode_judgement,
    _decision_inputs,
    _packet_ids,
    _restore_packet_ids,
    decision_point_id,
    finalize_decision_judgement,
    group_candidates_by_decision,
    build_candidate_checks,
    legacy_l3_prompt_sha256,
    prompt_sha256 as l3_prompt_sha256,
    slice_l3_rubric,
)
from .llm_client import LLMBackend, LLMCallResult, LLMError, _find_binary, subscription_cli_env
from .model_router import detect_available_harnesses
from .pipeline import _extract_d5_session_context
from .sampler import (
    DEFAULT_MAX_DECISIONS, DEFAULT_MAX_SESSIONS, compute_snapshot_gap_stats, plan_decision_sample, plan_episode_sample,
    plan_semantic_sample,
)
from .schemas import hydrate_l3_response, validate_finalized_checks, validate_l2_session, validate_l2_window, validate_l3_output
from .scoring import CAPTURE_DEGRADED_GAP_RATIO, aggregate_scores, render_profile_markdown
from .submission import build_and_save_submission, render_submission_preview

DEFAULT_SOFT_MAX_BYTES = 38000
DEFAULT_MAX_ITEMS_PER_SHARD = 5
DEFAULT_TARGET_WORKERS = 12
LOW_LOG_MIN_SCORABLE_SESSIONS = 5
LOW_LOG_MIN_SCORABLE_TURNS = 10
_L3_WORKER_PROTOCOL = "candidate_rules_v1"
_L3_WORKER_OUTPUT = """## 分片执行与输出契约

1. 完整读取分配到的 shard JSON 文件，若分次读取则读到 EOF。
2. 按 `items[]` 逐项判定。一个 item 是同一工作弧在一个决策时点的候选组。只使用当前 item 的证据、轮号和候选对象，禁止引用同包其他 item 的材料或判定。若含 `validation_feedback`，按该 item 的反馈修正。
3. 每个候选恰好返回一次，只输出当前 item 的 `candidate_id` 短号及下列判定字段。程序按短号回填题号、事件和对象。
   - `verdict`（仅 D1-C2 和 D3-C3 可以输出 `NO_OPPORTUNITY`）
   - `actor_attribution`（取 `human_authored` / `human_selected_ai_proposal` / `human_conditional_delegation` / `upstream_agent_prompt_excluded` / `model_only_uncredited` 之一；`NO_OPPORTUNITY` 用 `human_authored`）
   - `evidence_turns`（`STRONG`、`BASIC`、`FAIL` 必须非空且全部落在当前 item 的轮次内；`EXCLUDED_MODEL_ONLY` 和 `NO_OPPORTUNITY` 可为空）
   - `reason`（最多 25 字的一句定性，严禁抄写长原话）
4. 将完整回执写入 `output_path`。顶层为 `{"binding": <原样复制输入的 binding 对象>, "results": {"<item_id>": {"checks": [...]}}}`。`results` 必须恰好覆盖全部 `item_id`。确认文件已写入后回复 `DONE <shard_id> (<N> items)`。
"""


def _json_text(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def _atomic_replace_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    try:
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, data: Any) -> None:
    _atomic_replace_text(path, _json_text(redact_data(data)))


def _atomic_write_jsonl(path: Path, records: list[dict]) -> None:
    _atomic_replace_text(path, "".join(json.dumps(redact_data(row), ensure_ascii=False) + "\n" for row in records))


def _locked_eval_dir(output_dir):
    odir = Path(output_dir)
    if redact_text(str(odir.resolve())) != str(odir.resolve()):
        raise ValueError("Choose a GUI output path without credential-like text.")
    odir.mkdir(parents=True, exist_ok=True)
    return (odir / ".bridge.lock").open("ab")


def _serialized_stage(func):
    """One cooperating publisher at a time, including calibration on the same eval directory."""
    @wraps(func)
    def run(snapshot_dir, output_dir, **kwargs):
        with _locked_eval_dir(output_dir) as lock, exclusive_lock(lock):
            return redact_data(func(snapshot_dir, output_dir, **kwargs))
    return run


def _serialized_canary(func):
    @wraps(func)
    def run(output_dir, **kwargs):
        with _locked_eval_dir(output_dir) as lock, exclusive_lock(lock):
            return redact_data(func(output_dir, **kwargs))
    return run


class _DictReplayBackend(LLMBackend):
    """Use only the response to the exact synthetic prompt the production judge now requests."""
    backend_name = "host_subagent_replay"

    def __init__(self, model_id: str, by_prompt: dict[str, dict]) -> None:
        self._model_id = model_id
        self.by_prompt = by_prompt

    @property
    def model_id(self) -> str:
        return self._model_id

    def _call_once(self, *, system_prompt: str, user_prompt: str, schema: dict, schema_name: str) -> LLMCallResult:
        if user_prompt not in self.by_prompt:
            raise LLMError("No matched GUI worker receipt for this synthetic prompt.")
        return LLMCallResult(data=self.by_prompt[user_prompt], backend=self.backend_name,
                             model=self._model_id, latency_ms=1, usage={})


def _subscription_cli_ready(harness: str) -> bool:
    """Use local login status to confirm the CLI can use a subscription; return no account data."""
    commands = {"codex_cli": ("codex", "login", "status"),
                "claude_cli": ("claude", "auth", "status", "--json")}
    command = commands.get(harness)
    if command is None:
        return False
    binary = _find_binary(command[0])
    if not binary:
        return False
    try:
        proc = subprocess.run(
            [binary, *command[1:]], env=subscription_cli_env(), stdin=subprocess.DEVNULL,
            capture_output=True, encoding="utf-8", errors="replace", timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if proc.returncode != 0:
        return False
    if harness == "codex_cli":
        # Codex versions may write the status line to stderr.
        lines = (proc.stdout + "\n" + proc.stderr).splitlines()
        return any(line.strip().casefold() == "logged in using chatgpt" for line in lines)
    try:
        status = json.loads(proc.stdout)
    except ValueError:
        return False
    return (isinstance(status, dict) and status.get("loggedIn") is True
            and status.get("apiProvider") == "firstParty"
            and status.get("authMethod") in ("claude.ai", "oauth_token", "oauth")
            and status.get("subscriptionType") in ("pro", "max", "team", "enterprise"))


def preflight_snapshot(
    snapshot_dir: Path | str,
    *,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Inspect an L1 snapshot for low-log / web-only readiness and available execution tracks."""
    sdir = Path(snapshot_dir)
    canon_path = sdir / "canonical_sessions.jsonl"
    if not canon_path.is_file():
        return {
            "readiness_status": "empty_or_web_only",
            "total_sessions": 0,
            "scorable_sessions": 0,
            "total_turns": 0,
            "scorable_turns": 0,
            "gap_ratio": 1.0,
            "clients_detected": [],
            "local_cli_harnesses": [],
            "recommended_track": "stop_friendly_notice",
            "friendly_message_zh": (
                "本次在本机没有找到可读的 AI Agent 本地会话日志（可能平时主要在网页端使用，或尚未在本机运行过桌面/CLI Agent）。"
                "不需要手动折腾导出了——等你开始在本地 Agent 客户端里日常协作一段时间后，再随时跑一次即可获得完整的五维体检。"
            ),
        }

    sessions, raw_telemetry, manifest_sha = load_snapshot_sessions(sdir)
    total_sessions = len(sessions)
    sample_preview = plan_semantic_sample(sessions, max_sessions=DEFAULT_MAX_SESSIONS)
    sp_meta = sample_preview.metadata
    scorable_sessions = sp_meta["total_scorable_sessions"]
    metadata_only_sessions = sp_meta["excluded_non_scorable_sessions"].get("metadata_only", 0)
    gap = sp_meta["full_snapshot_gap_stats"]
    total_turns, gap_turns = gap["total_turns"], gap["gap_turns"]
    scorable_turns = total_turns - gap_turns
    gap_ratio = gap["gap_ratio"]
    clients_counts = Counter(str(s.get("client") or "unknown") for s in sessions)

    if scorable_sessions == 0:
        status = "empty_or_web_only"
        msg = (
            "本机扫描未发现包含可读对话正文的本地 Agent 会话（仅检测到空白记录或纯网页索引）。"
            "目前网页端记录不做复杂手动导出引导——欢迎后续使用 Codex、Claude Code、Antigravity、Cursor 等本地 Agent 工具协作一段时间后再来体检！"
        )
    elif gap_ratio > CAPTURE_DEGRADED_GAP_RATIO:
        status = "capture_degraded"
        msg = (
            f"共扫描到 {total_sessions} 场会话，但有 {gap_ratio*100:.1f}% 的轮次缺少本地正文（metadata_only），"
            "触发采集残缺保护：可以继续看 M 层使用统计和可读片段反馈，但综合总分不会按新手扣分。"
        )
    elif scorable_sessions < LOW_LOG_MIN_SCORABLE_SESSIONS or scorable_turns < LOW_LOG_MIN_SCORABLE_TURNS:
        status = "low_log_warning"
        msg = (
            f"本机可读本地会话偏少（仅 {scorable_sessions} 场 / {scorable_turns} 轮可读发言）。"
            "可以继续查看已观测维度；是否达到毕业门槛将在判分后按五维覆盖与实际题数确定。"
        )
    else:
        status = "ready"
        msg = (
            f"扫描就绪：共 {total_sessions} 场本地会话（可读 {scorable_sessions} 场 / {scorable_turns} 轮，"
            f"覆盖 {len(clients_counts)} 个客户端），可直接开始静默语义评估。"
        )

    cli_harnesses = []
    if status == "empty_or_web_only":
        recommended_track = "stop_friendly_notice"
    else:
        try:
            cli_harnesses = [h for h, _reason in detect_available_harnesses(allow_paid_api=False)
                             if _subscription_cli_ready(h)]
        except LLMError:
            pass
        recommended_track = "local_cli" if cli_harnesses else "host_subagent"

    res = {
        "readiness_status": status,
        "snapshot_manifest_sha256": manifest_sha,
        "total_sessions": total_sessions,
        "scorable_sessions": scorable_sessions,
        "metadata_only_sessions": metadata_only_sessions,
        "total_turns": total_turns,
        "scorable_turns": scorable_turns,
        "unscorable_gap_turns": gap_turns,
        "gap_ratio": round(gap_ratio, 4),
        "clients_detected": dict(sorted(clients_counts.items(), key=lambda kv: -kv[1])),
        "sampling_preview": {
            "default_max_sessions": DEFAULT_MAX_SESSIONS,
            "will_sample": sp_meta["sampled_sessions"] < sp_meta["total_scorable_sessions"],
            "policy": sp_meta["policy"],
            "total_scorable_sessions": sp_meta["total_scorable_sessions"],
            "planned_sampled_sessions": sp_meta["sampled_sessions"],
            "default_max_decisions": DEFAULT_MAX_DECISIONS,
        },
        "active_days": ((raw_telemetry.get("M1") or {}).get("active_days")) if raw_telemetry else None,
        "local_cli_harnesses": cli_harnesses,
        "recommended_track": recommended_track,
        "friendly_message_zh": msg,
    }
    if output_dir is not None:
        _atomic_write_json(Path(output_dir) / "preflight.json", res)
    return res


def _gui_canary_key(stage, model, suite_id, suite_sha, input_sha, *, prompt_sha=None):
    return dict(stage_kind=f"host_canary_{stage}", manifest_sha256=suite_sha,
                spec_version=L2_SPEC_VERSION if stage == "l2" else L3_RUBRIC_VERSION,
                judge_model=model, prompt_sha256=prompt_sha or _gui_prompt_sha(stage), target_key=f"{suite_id}:{input_sha}")


def _l3_items(view: SessionView, ep: dict, candidates: list[dict], item_prefix: str) -> list[dict]:
    groups = list(_decision_inputs(view, ep, candidates))
    items = []
    for cutoff, routing, prompt, valid in groups:
        item_id = item_prefix if len(groups) == 1 else f"{item_prefix}::at:{cutoff}"
        items.append({"item_id": item_id, "decision_turn": cutoff, "target_key": view.target_key, "candidates": routing,
                      "valid_turns": sorted(valid), "prompt": prompt})
    return items


def _selected_l3_units(pairs, plan, *, by_decision: bool):
    for view, record in pairs:
        for episode in record["episodes"]:
            ep_uid = episode["ep_uid"]
            if by_decision:
                cutoffs = plan.selected_points.get(ep_uid)
                if cutoffs:
                    candidates = build_candidate_checks(view, episode)
                    for cutoff, group in group_candidates_by_decision(episode, candidates):
                        if cutoff in cutoffs:
                            yield view, episode, decision_point_id(ep_uid, cutoff), cutoff, group
            elif ep_uid in plan.selected_ids:
                yield view, episode, ep_uid, None, build_candidate_checks(view, episode)


@_serialized_canary
def export_canary_pack(
    output_dir: Path | str,
    *,
    judge_model: str,
    suite_path: Path | str | None = None,
    canary_cache_path: Path | str | None = DEFAULT_CANARY_CACHE_PATH,
) -> dict[str, Any]:
    """Issue the entire synthetic suite in two independently bound stage packets."""
    cdir = Path(output_dir) / "canary"
    suite, sha = load_canary_suite(suite_path)
    suite_id = suite["canary_suite_id"]
    items = {"l2": [], "l3": []}
    cases_requested = {"l2": 0, "l3": 0}
    for case in suite["cases"]:
        view, _ = build_canary_case_view(case)
        cid = case["case_id"]
        turns = [t for rk, rt in _split_readable_and_gap_runs(view.turns) if rk == "scorable" for t in rt]
        if turns:
            items["l2"].append({"item_id": cid, "expected_turn_indices": [t.turn_index for t in turns],
                                "prompt": _render_window_prompt(view, turns)})
            cases_requested["l2"] += 1
        case_items = []
        for ep in case["gold_l2_episodes"]:
            prefix = cid if len(case["gold_l2_episodes"]) == 1 else f"{cid}:{ep['ep_uid']}"
            case_items.extend(_l3_items(view, ep, build_candidate_checks(view, ep), prefix))
        items["l3"].extend(case_items)
        cases_requested["l3"] += bool(case_items)
    run_id = uuid.uuid4().hex
    # Replay and cache identities must use the same bytes as the published canary packets.
    items = redact_data(items)
    if canary_cache_path is not None:
        with SemanticCache(canary_cache_path) as cache:
            hits = [cache.get(**_gui_canary_key(stage, judge_model, suite_id, sha, _digest(items[stage]))) for stage in ("l2", "l3")]
        if all(hit and hit[0].get("passed") for hit in hits):
            _atomic_write_json(cdir / "manifest.json", {"run_id": run_id, "cached": True, "judge_model": judge_model,
                                                      "canary_sha256": sha})
            summary = {"cached": True, "run_id": run_id, "passed": True, "judge_model": judge_model,
                       "canary_suite_id": suite_id, "canary_sha256": sha, "calibration_status": "calibrated",
                       "prompt_sha256": {stage: _gui_prompt_sha(stage) for stage in ("l2", "l3")},
                       "l2_canary": hits[0][0], "l3_canary": hits[1][0]}
            _atomic_write_json(cdir / "canary_result.json", summary)
            return summary

    result = {"run_id": run_id, "cached": False, "judge_model": judge_model, "canary_suite_id": suite_id, "canary_sha256": sha}
    for stage in ("l2", "l3"):
        binding = _binding(stage, judge_model, sha, run_id)
        directory = cdir / (stage + "_shards") / run_id
        shards = [_write_shard(directory, "shard_0000", items[stage], binding, DEFAULT_SOFT_MAX_BYTES)]
        result[stage + "_shards"] = shards
        result[stage + "_binding"] = binding
        result[stage + "_case_count"] = cases_requested[stage]
    _atomic_write_json(cdir / "manifest.json", result)
    (cdir / "canary_result.json").unlink(missing_ok=True)
    return result


@_serialized_canary
def score_canary_pack(
    output_dir: Path | str,
    *,
    judge_model: str,
    suite_path: Path | str | None = None,
    canary_cache_path: Path | str | None = DEFAULT_CANARY_CACHE_PATH,
) -> dict[str, Any]:
    cdir = Path(output_dir) / "canary"
    suite, sha = load_canary_suite(suite_path)
    manifest = _read_json(cdir / "manifest.json")
    if manifest.get("judge_model") != judge_model or manifest.get("canary_sha256") != sha:
        raise ValueError("Current calibration manifest is for a different model or suite.")
    if manifest.get("cached"):
        result = _read_json(cdir / "canary_result.json")
        l2_prompt = _gui_prompt_sha("l2")
        allowed_prompts = [{"l2": l2_prompt, "l3": _gui_prompt_sha("l3", compact=compact)}
                           for compact in (True, False)]
        if result.get("run_id") != manifest["run_id"] or result.get("prompt_sha256") not in allowed_prompts:
            raise ValueError("Calibration cache export is out of date; export new calibration packets.")
        return result
    summary = {"cached": False, "run_id": manifest["run_id"], "judge_model": judge_model, "canary_suite_id": suite["canary_suite_id"],
               "canary_sha256": sha, "prompt_sha256": {stage: _gui_prompt_sha(stage) for stage in ("l2", "l3")}}
    for stage, probe in (("l2", probe_l2_candidate), ("l3", probe_l3_candidate)):
        bind = manifest[stage + "_binding"]
        if not _binding_matches(bind, stage, judge_model, sha, manifest["run_id"]):
            raise ValueError("Synthetic probe manifest identity has changed; export a new calibration.")
        summary["prompt_sha256"][stage] = bind["prompt_sha256"]
        items, outputs, _ = _read_shards({"binding": bind, "shards": manifest[stage + "_shards"]})
        if items.keys() != outputs.keys():
            raise ValueError(f"Missing or mismatched {stage} calibration receipts; complete the active calibration.")
        legacy_l3 = stage == "l3" and bind.get("worker_protocol") != _L3_WORKER_PROTOCOL
        replay = _DictReplayBackend(judge_model, {
            it["prompt"]: outputs[key] for key, it in items.items()
            if not legacy_l3 or not validate_l3_output(outputs[key], it["candidates"], set(it["valid_turns"]))
        })
        score = probe(replay, suite_path=suite_path, workers=1, max_retries=1)
        summary[stage + "_canary"] = score
        if canary_cache_path is not None and score["passed"]:
            with SemanticCache(canary_cache_path) as cache:
                cache.put(**_gui_canary_key(stage, judge_model, suite["canary_suite_id"], sha,
                                            _digest(list(items.values())), prompt_sha=bind["prompt_sha256"]), payload=score)
    passed = sum(summary[stage + "_canary"]["passed"] for stage in ("l2", "l3"))
    summary["passed"] = passed == 2
    summary["calibration_status"] = ("uncalibrated", "partial_calibrated", "calibrated")[passed]
    _atomic_write_json(cdir / "canary_result.json", summary)
    return summary


def _load_selected_views(
    snapshot_dir: Path | str,
    *,
    session_ids: set[str] | None = None,
    clients: set[str] | None = None,
    limit: int | None = None,
    max_sessions: int | None = DEFAULT_MAX_SESSIONS,
    force_full: bool = False,
    stratified_sample: int | None = None,
    sample_seed: int = 20261127,
) -> tuple[list[SessionView], dict[str, Any], str, dict[str, float], dict[str, Any]]:
    sessions, raw_telemetry, manifest_sha = load_snapshot_sessions(snapshot_dir)
    filtered = sessions
    if session_ids:
        filtered = [s for s in filtered if s.get("session_id") in session_ids]
    if clients:
        filtered = [s for s in filtered if s.get("client") in clients]

    if force_full and stratified_sample is not None:
        raise ValueError("--full and --sample-stratified are mutually exclusive")
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit must be nonnegative")
        filtered = filtered[:limit]
    plan = plan_semantic_sample(filtered, max_sessions=max_sessions if stratified_sample is None else stratified_sample,
                                salt=str(sample_seed), force_full=force_full)
    selected = plan.selected_sessions
    sampling_meta = {**plan.metadata, "total_snapshot_sessions": len(sessions),
                     "full_snapshot_gap_stats": compute_snapshot_gap_stats(sessions), "selected_sessions": len(selected),
                     "filtered_run": clients is not None or session_ids is not None or limit is not None}
    if limit is not None:
        sampling_meta["limit_applied"] = limit

    evidence = SnapshotEvidence(snapshot_dir)
    owners = index_session_turns(sessions)
    views = [
        build_session_view(
            sessions,
            s,
            owners_by_event=owners, evidence=evidence,
            d5_context=_extract_d5_session_context(raw_telemetry, str(s.get("client")), str(s.get("session_id"))),
        )
        for s in selected
    ]
    return views, raw_telemetry, manifest_sha, plan.session_weights, sampling_meta


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _worker_guide(stage: str) -> str:
    guide = Path(__file__).resolve().parents[1] / "skills/else-human-bench/references" / f"{stage}_worker_prompt.md"
    return guide.read_text(encoding="utf-8")


def _gui_prompt_sha(stage: str, *, compact: bool = True) -> str:
    if stage == "l2":
        base = l2_prompt_sha256()
    else:
        base = l3_prompt_sha256() if compact else legacy_l3_prompt_sha256()
    sources = [base, _worker_guide(stage)]
    if stage == "l3" and compact:
        sources.extend((_L3_WORKER_PROTOCOL, _L3_WORKER_OUTPUT))
    return _digest(sources)


def _binding(stage: str, model: str, snapshot_sha: str, run_id: str, *, compact: bool = True) -> dict:
    if redact_text(model) != model:
        raise ValueError("GUI judge identifier contains credential-like text.")
    tier = model.casefold().replace("-", "_")
    if stage == "l2" and any(token in tier for token in ("flash_lite", "hydrogen")):
        raise ValueError("L2 requires a balanced host model; this ultra-light tier is unsupported.")
    binding = {
        "run_id": run_id,
        "stage": stage,
        "snapshot_manifest_sha256": snapshot_sha,
        "judge_model": model,
        "spec_version": L2_SPEC_VERSION if stage == "l2" else L3_RUBRIC_VERSION,
        "prompt_sha256": _gui_prompt_sha(stage, compact=compact),
    }
    if stage == "l3" and compact:
        binding["worker_protocol"] = _L3_WORKER_PROTOCOL
    return binding


def _binding_matches(binding: dict, stage: str, model: str, snapshot_sha: str, run_id: str) -> bool:
    compact = binding.get("worker_protocol") == _L3_WORKER_PROTOCOL
    original_binding = {key: value for key, value in binding.items() if key != "selection_sha256"}
    return original_binding == _binding(stage, model, snapshot_sha, run_id, compact=compact)


def _l3_selection_sha(manifest: dict) -> str:
    fields = ("l2_run_id", "l2_records_sha256", "l2_sampling_sha256", "episode_weights", "ep_meta", "sampling_meta")
    return _digest(redact_data([manifest[key] for key in fields]))


def _l2_sampling_sha(manifest: dict) -> str:
    fields = ("max_episodes", "max_decisions", "sample_salt", "session_weights", "sampling_meta")
    return _digest([manifest.get(key) for key in fields])


def _l3_shard_prompt(items: list[dict]) -> str:
    if not items:
        return "本分片没有候选判定。将原样 binding 与空 results 写到 output_path。\n"
    check_ids = {candidate["check_id"] for item in items for candidate in item["candidates"]}
    guide = slice_l3_rubric(_worker_guide("l3"), check_ids)
    rubric, marker, _ = guide.partition("\n输出必须是严格 JSON。")
    if not marker:
        raise ValueError("L3 worker guide lacks its output section.")
    return redact_text(rubric.rstrip() + "\n\n" + _L3_WORKER_OUTPUT)


def _shard_payload(directory: Path, name: str, items: list[dict], stage_binding: dict) -> dict:
    return {"shard_id": name, "binding": {**stage_binding, "shard_id": name, "input_sha256": _digest(items)},
            "output_path": str((directory / f"{name}_out.json").resolve()), "items": items}


def _write_shard(directory: Path, name: str, items: list[dict], stage_binding: dict, soft_max_bytes: int) -> dict:
    inp = (directory / f"{name}.json").resolve()
    # Digest what is actually sent, including cleaned retry feedback, before first writing any bytes.
    packet = _shard_payload(directory, name, redact_data(items), stage_binding)
    _atomic_write_json(inp, packet)
    size = inp.stat().st_size
    shard = {"shard_id": name, "input_path": str(inp), "output_path": packet["output_path"], "binding": packet["binding"],
             "item_ids": [it["item_id"] for it in packet["items"]], "item_count": len(items),
             "size_kb": round(size / 1024, 1), "needs_multi_read": size > soft_max_bytes}
    if stage_binding.get("worker_protocol") == _L3_WORKER_PROTOCOL:
        prompt_path = inp.with_name(f"{name}_prompt.md")
        _atomic_replace_text(prompt_path, _l3_shard_prompt(packet["items"]))
        shard["worker_prompt_path"] = str(prompt_path)
    return shard


def _round_robin_sessions(items: list[dict]):
    queues = {}
    for item in items:
        queues.setdefault(item["target_key"], deque()).append(item)
    active = deque(queues.values())
    while active:
        queue = active.popleft()
        yield queue.popleft()
        if queue:
            active.append(queue)


def _write_shards(odir: Path, items: list[dict], binding: dict, soft_max_bytes: int, max_items: int,
                  *, prefix: str = "shard", start: int = 0) -> list[dict]:
    if soft_max_bytes < 1 or max_items < 1:
        raise ValueError("soft_max_bytes and max_items_per_shard must be positive")
    directory = odir / (binding["stage"] + "_shards") / binding["run_id"]
    shards = []
    pending = []
    session_keys = set()
    isolate_sessions = binding["stage"] == "l3"
    items = redact_data(items)  # Size estimates below use the post-redaction UTF-8 packets.
    ordered = _round_robin_sessions(items) if isolate_sessions else items
    for item in ordered:
        name = f"{prefix}_{start + len(shards):04d}"
        split = len(pending) >= max_items or (isolate_sessions and item["target_key"] in session_keys)
        if pending and not split:
            candidate = _shard_payload(directory, name, [*pending, item], binding)
            split = len(_json_text(candidate).encode("utf-8")) > soft_max_bytes
        if split:
            shards.append(_write_shard(directory, name, pending, binding, soft_max_bytes))
            pending = []
            session_keys.clear()
        pending.append(item)
        session_keys.add(item["target_key"])
    if pending:
        name = f"{prefix}_{start + len(shards):04d}"
        shards.append(_write_shard(directory, name, pending, binding, soft_max_bytes))
    return shards


def _read_json(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_shards(manifest: dict) -> tuple[dict, dict, dict]:
    """Only accept packets listed in the active manifest, including its explicitly issued retries."""
    items, results, issues = {}, {}, {}
    for shard in manifest["shards"] + manifest.get("retry_shards", []):
        packet = _read_json(shard["input_path"])
        if packet != redact_data(packet):
            raise ValueError("This shard predates credential redaction; re-export the affected stage.")
        expected = {**manifest["binding"], "shard_id": shard["shard_id"], "input_sha256": _digest(packet["items"])}
        if packet.get("binding") != expected or shard.get("binding") != expected:
            raise ValueError("Exported shard was modified or belongs to another run; re-export the stage.")
        ids = {it["item_id"] for it in packet["items"]}
        if ids != set(shard["item_ids"]) or len(ids) != len(packet["items"]):
            raise ValueError("Exported item IDs do not match the manifest.")
        for it in packet["items"]:
            items.setdefault(it["item_id"], it)
        inp = Path(shard["input_path"])
        out = Path(shard["output_path"])
        if (inp.name != shard["shard_id"] + ".json" or inp.parent.name != expected["run_id"]
                or out != inp.with_name(shard["shard_id"] + "_out.json")
                or packet.get("output_path") != str(out) or inp.resolve() != inp or out.resolve() != out):
            raise ValueError("GUI receipt path does not match the actively bound shard.")
        if expected.get("worker_protocol") == _L3_WORKER_PROTOCOL:
            prompt_path = inp.with_name(f"{shard['shard_id']}_prompt.md")
            if (shard.get("worker_prompt_path") != str(prompt_path) or prompt_path.resolve() != prompt_path
                    or not prompt_path.is_file() or prompt_path.read_text(encoding="utf-8") != _l3_shard_prompt(packet["items"])):
                raise ValueError("Exported L3 worker rules were modified or are missing; re-export the stage.")
        try:
            receipt = _read_json(out)
        except FileNotFoundError:
            continue
        except (ValueError, UnicodeError):
            receipt = None
        if not isinstance(receipt, dict) or receipt.get("binding") != expected:
            issues.update(dict.fromkeys(ids, "missing or mismatched receipt binding"))
            continue
        # A GUI worker writes its own file. Only its verified active receipt is
        # eligible for atomic sanitation, even when the worker supplied extra diagnostics.
        clean_receipt = redact_data(receipt)
        if clean_receipt != receipt:
            _atomic_write_json(out, clean_receipt)
        payload = clean_receipt.get("results")
        if not isinstance(payload, dict) or not ids.issuperset(payload):
            issues.update(dict.fromkeys(ids, "receipt contains unassigned results or lacks an item map"))
            continue
        # A correctly bound but interrupted worker may return only some items.
        # Keep its known results, and let per-item validators request only the gaps.
        issues.update(dict.fromkeys(ids.difference(payload), "missing item in bound receipt"))
        results.update(payload)
    return items, results, issues


def _retry_failed(manifest_path: Path, manifest: dict, errors: list[dict], items: dict) -> list[dict]:
    previous = manifest.setdefault("retry_shards", [])
    retry_items = [{**items[error["item_id"]], "validation_feedback": error["errors"]} for error in errors]
    max_items = 1 if manifest["binding"]["stage"] == "l2" else manifest.get("max_items_per_shard", 1)
    retries = _write_shards(manifest_path.parent, retry_items, manifest["binding"], manifest["soft_max_bytes"],
                            max_items, prefix="retry", start=len(previous))
    previous.extend(retries)
    _atomic_write_json(manifest_path, manifest)
    return retries


def _valid_cached_l2(hit, view, judge_model, prompt_sha, manifest_sha, cache_key):
    if hit is None:
        return False
    payload, meta = hit
    return (meta.get("input_sha256") == cache_key and meta.get("payload_sha256") == _digest(payload)
            and payload.get("session_key") == view.session_key and payload.get("total_turns") == len(view.turns)
            and payload.get("judge_model") == judge_model and payload.get("prompt_sha256") == prompt_sha
            and payload.get("l2_spec_version") == L2_SPEC_VERSION and payload.get("snapshot_manifest_sha256") == manifest_sha
            and valid_l2_episodes(view, payload.get("episodes")))


def _l3_cache_key(manifest_sha, judge_model, prompt_sha, meta):
    return dict(stage_kind="l3", manifest_sha256=manifest_sha, spec_version=L3_RUBRIC_VERSION,
                judge_model=judge_model, prompt_sha256=prompt_sha, target_key=meta["cache_key"])


def _l3_valid_turns(meta):
    return {cid: set(group["valid_turns"]) for group in meta["groups"].values() for cid in group["id_map"].values()}


def _read_l3_checkpoint(cache, manifest_sha, judge_model, prompt_sha, unit_id, meta):
    hit = cache.get(**_l3_cache_key(manifest_sha, judge_model, prompt_sha, meta))
    if hit is None:
        return None
    record = hit[0]
    if (record.get("ep_uid") != unit_id or record.get("prompt_sha256") != prompt_sha
            or record.get("judge_model") != judge_model
            or record.get("source_ep_uid") != meta.get("source_ep_uid")
            or record.get("decision_cutoff") != meta.get("decision_cutoff")
            or validate_finalized_checks(record, meta["candidates"], _l3_valid_turns(meta))):
        return None
    return record


def _reusable_l3_export(path, cache, stage_binding, stage_inputs):
    if not path.is_file():
        return None
    try:
        prior = _read_json(path)
        binding = prior["binding"]
        if (not all(prior.get(key) == value for key, value in stage_inputs.items())
                or not _binding_matches(binding, "l3", stage_binding["judge_model"],
                                        stage_binding["snapshot_manifest_sha256"], binding["run_id"])
                or stage_binding.get("worker_protocol") != binding.get("worker_protocol")
                or binding.get("selection_sha256") != _l3_selection_sha(prior)):
            return None
        for unit_id, meta in prior["ep_meta"].items():
            if meta.get("cached") and _read_l3_checkpoint(cache, binding["snapshot_manifest_sha256"],
                                                           binding["judge_model"], binding["prompt_sha256"],
                                                           unit_id, meta) is None:
                return None
        _read_shards(prior)
    except (OSError, KeyError, TypeError, ValueError):
        return None
    return prior


@_serialized_stage
def export_l2_shards(
    snapshot_dir: Path | str,
    output_dir: Path | str,
    *,
    judge_model: str,
    target_workers: int = DEFAULT_TARGET_WORKERS,
    soft_max_bytes: int = DEFAULT_SOFT_MAX_BYTES,
    max_items_per_shard: int = DEFAULT_MAX_ITEMS_PER_SHARD,
    cache_path: Path | str | None = None,
    max_episodes: int | None = None,
    max_decisions: int | None = None,
    session_ids: set[str] | None = None,
    clients: set[str] | None = None,
    limit: int | None = None,
    max_sessions: int | None = DEFAULT_MAX_SESSIONS,
    force_full: bool = False,
    stratified_sample: int | None = None,
    sample_seed: int = 20261127,
) -> dict[str, Any]:
    """Pack uncached L2 windows into byte- and item-bounded worker packets."""
    if max_items_per_shard < 1 or soft_max_bytes < 1:
        raise ValueError("soft_max_bytes and max_items_per_shard must be positive")
    if max_episodes is not None and max_decisions is not None:
        raise ValueError("--max-episodes and --max-decisions are mutually exclusive")
    if any(limit is not None and limit < 1 for limit in (max_episodes, max_decisions)):
        raise ValueError("L3 sampling limits must be positive")
    odir = Path(output_dir)
    odir.mkdir(parents=True, exist_ok=True)
    views, _raw_tel, manifest_sha, session_weights, sampling_meta = _load_selected_views(
        snapshot_dir,
        session_ids=session_ids,
        clients=clients,
        limit=limit,
        max_sessions=max_sessions,
        force_full=force_full,
        stratified_sample=stratified_sample,
        sample_seed=sample_seed,
    )
    stage_binding = _binding("l2", judge_model, manifest_sha, uuid.uuid4().hex)
    p_sha = stage_binding["prompt_sha256"]
    cpath = Path(cache_path) if cache_path is not None else (odir / "semantic_cache.sqlite")
    cache = SemanticCache(cpath)

    pending_by_session: dict[str, list[dict[str, Any]]] = {}
    session_meta: dict[str, Any] = {}
    cached_sessions = 0

    try:
        for v in views:
            tkey = v.target_key
            session_items = []
            run_specs = []
            for r_idx, run in enumerate(plan_l2_windows(v)):
                if run["kind"] != "windows":
                    run_specs.append(run)
                    continue
                windows = []
                for w_idx, window in enumerate(run["windows"]):
                    indices = window["indices"]
                    iid = f"{tkey}::r{r_idx}::w{w_idx}"
                    session_items.append({"item_id": iid, "target_key": tkey,
                                          "expected_turn_indices": indices, "prompt": window["prompt"]})
                    windows.append({"item_id": iid, "indices": indices, "request_chars": window["request_chars"]})
                run_specs.append({"kind": "windowed", "windows": windows})
            cache_key = _digest([max_items_per_shard, soft_max_bytes, tkey, run_specs, session_items])
            hit = cache.get(stage_kind="l2", manifest_sha256=manifest_sha, spec_version=L2_SPEC_VERSION,
                            judge_model=judge_model, prompt_sha256=p_sha, target_key=cache_key)
            ok = _valid_cached_l2(hit, v, judge_model, p_sha, manifest_sha, cache_key)
            if ok:
                cached_sessions += 1
            else:
                pending_by_session[tkey] = session_items
            session_meta[tkey] = {"session_key": v.session_key, "total_turns": len(v.turns), "cache_key": cache_key,
                                  "cached": ok, "runs": [] if ok else run_specs, "window_count": len(session_items)}
    finally:
        cache.close()

    shard_manifest = []
    pending_views = [view for view in views if pending_by_session.get(view.target_key)]
    for unit in pack_l2_work_units(pending_views):
        items = [item for view in unit for item in pending_by_session[view.target_key]]
        # The shared planner admits only complete short sessions to groups. Every
        # other window is an independent dispatch, including windows of one long session.
        limit_per_shard = min(max_items_per_shard, L2_BATCH_MAX_SESSIONS) if len(unit) == len(items) else 1
        shard_manifest.extend(_write_shards(odir, items, stage_binding, soft_max_bytes, limit_per_shard,
                                            start=len(shard_manifest)))

    manifest = {
        "created_at": time.time(),
        "binding": stage_binding,
        "soft_max_bytes": soft_max_bytes,
        "max_items_per_shard": max_items_per_shard,
        "suggested_workers": target_workers,
        "max_episodes": None if force_full else max_episodes,
        "max_decisions": (DEFAULT_MAX_DECISIONS if max_decisions is None else max_decisions)
                         if not force_full and max_episodes is None else None,
        "sample_salt": str(sample_seed),
        "snapshot_dir": str(Path(snapshot_dir).resolve()),
        "snapshot_manifest_sha256": manifest_sha,
        "judge_model": judge_model,
        "prompt_sha256": p_sha,
        "cache_path": str(cpath),
        "total_sessions": len(views),
        "cached_sessions": cached_sessions,
        "total_work_items": sum(map(len, pending_by_session.values())),
        "sampling_meta": sampling_meta,
        "session_weights": session_weights,
        "shards": shard_manifest,
        "session_meta": session_meta,
    }
    _atomic_write_json(odir / "l2_manifest.json", manifest)
    return manifest


@_serialized_stage
def import_l2_and_export_l3(
    snapshot_dir: Path | str,
    output_dir: Path | str,
    *,
    judge_model: str,
    l3_judge_model: str | None = None,
    target_workers: int = DEFAULT_TARGET_WORKERS,
    soft_max_bytes: int | None = None,
    max_items_per_shard: int | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Validate L2 subagent outputs, checkpoint valid sessions to SQLite, export retries or L3 shards."""
    odir = Path(output_dir)
    manifest = json.loads((odir / "l2_manifest.json").read_text(encoding="utf-8"))
    if soft_max_bytes is None:
        soft_max_bytes = manifest["soft_max_bytes"]
    if max_items_per_shard is None:
        max_items_per_shard = manifest.get("max_items_per_shard", 1)
    if max_items_per_shard < 1 or soft_max_bytes < 1:
        raise ValueError("soft_max_bytes and max_items_per_shard must be positive")
    manifest_sha = manifest["snapshot_manifest_sha256"]
    sessions, raw_tel, current_sha = load_snapshot_sessions(snapshot_dir)
    binding = manifest.get("binding", {})
    if not binding or binding != _binding("l2", judge_model, current_sha, binding["run_id"]):
        raise ValueError("L2 manifest does not match the current snapshot, model or worker prompt; re-export L2.")
    l2_sha = binding["prompt_sha256"]
    l3_model = l3_judge_model or judge_model
    l3_binding = _binding("l3", l3_model, current_sha, uuid.uuid4().hex)
    l3_sha = l3_binding["prompt_sha256"]
    orig_items, raw_out, receipt_issues = _read_shards(manifest)

    selected_keys = {tuple(m["session_key"]) for m in manifest["session_meta"].values()}
    evidence = SnapshotEvidence(snapshot_dir)
    owners = index_session_turns(sessions)
    views_by_key = {
        f"{s['client']}:{s['session_id']}": build_session_view(
            sessions,
            s,
            owners_by_event=owners, evidence=evidence,
            d5_context=_extract_d5_session_context(raw_tel, str(s["client"]), str(s["session_id"])),
        )
        for s in sessions
        if (s.get("client"), s.get("session_id")) in selected_keys
    }

    cache = SemanticCache(manifest["cache_path"])
    errors: list[dict[str, Any]] = []
    l2_records: list[dict[str, Any]] = []
    total_items = 0
    valid_items = 0

    try:
        for tkey, smeta in manifest["session_meta"].items():
            view = views_by_key[tkey]
            if smeta.get("cached"):
                hit = cache.get(
                    stage_kind="l2",
                    manifest_sha256=manifest_sha,
                    spec_version=L2_SPEC_VERSION,
                    judge_model=judge_model,
                    prompt_sha256=l2_sha,
                    target_key=smeta["cache_key"],
                )
                if _valid_cached_l2(hit, view, judge_model, l2_sha, manifest_sha, smeta["cache_key"]):
                    l2_records.append(hit[0])
                    total_items += smeta.get("window_count", 0)
                    valid_items += smeta.get("window_count", 0)
                    continue
                raise ValueError("L2 checkpoint no longer exists; re-export L2.")

            all_raw_eps: list[dict[str, Any]] = []
            session_ok = True
            for rspec in smeta["runs"]:
                if rspec["kind"] in ("gap", "input_limit"):
                    all_raw_eps.append(rspec["episode"])
                elif rspec["kind"] == "windowed":
                    win_outputs = []
                    for wspec in rspec["windows"]:
                        total_items += 1
                        iid = wspec["item_id"]
                        indices = wspec["indices"]
                        obj = raw_out.get(iid)
                        if not isinstance(obj, dict):
                            errors.append({"item_id": iid, "errors": [receipt_issues.get(iid, "missing output")]})
                            session_ok = False
                            continue
                        errs = validate_l2_window(obj, indices)
                        if errs:
                            errors.append({"item_id": iid, "errors": errs})
                            session_ok = False
                            continue
                        valid_items += 1
                        win_outputs.append((indices, obj["episodes"]))
                    if session_ok:
                        stitched = stitch_window_episodes(win_outputs)
                        for ep in stitched:
                            all_raw_eps.append({**ep, "evidence_status": "scorable"})

            if session_ok:
                final_eps = _attach_episode_metadata(view, all_raw_eps)
                if validate_l2_session(final_eps, len(view.turns)):
                    raise ValueError("Stitched GUI windows failed the full-session coverage check.")
                rec = {
                    "source_blind_spots": view.source_blind_spots,
                    "snapshot_manifest_sha256": manifest_sha,
                    "l2_spec_version": L2_SPEC_VERSION,
                    "session_key": view.session_key,
                    "total_turns": len(view.turns),
                    "judge_model": judge_model,
                    "prompt_sha256": l2_sha,
                    "episodes": final_eps,
                }
                cache.put(
                    stage_kind="l2",
                    manifest_sha256=manifest_sha,
                    spec_version=L2_SPEC_VERSION,
                    judge_model=judge_model,
                    prompt_sha256=l2_sha,
                    target_key=smeta["cache_key"],
                    payload=rec,
                    meta={"execution_mode": "host_subagent", "input_sha256": smeta["cache_key"],
                          "payload_sha256": _digest(rec)},
                )
                l2_records.append(rec)

        if errors and not allow_partial:
            retry_specs = _retry_failed(odir / "l2_manifest.json", manifest, errors, orig_items)
            return {
                "status": "needs_retry",
                "valid_windows": valid_items,
                "total_windows": total_items,
                "complete_sessions": len(l2_records),
                "total_sessions": len(manifest["session_meta"]),
                "errors": errors,
                "retry_shards": retry_specs,
            }

        for record in l2_records:
            weight = manifest["session_weights"][":".join(record["session_key"])]
            record["session_inclusion_probability"] = 1.0 / weight
        # Persist complete L2 inventory, including unselected L3 candidates.
        _atomic_write_jsonl(odir / "l2_episodes.jsonl", l2_records)

        l3_manifest_path = odir / "l3_manifest.json"
        stage_inputs = {"l2_run_id": binding["run_id"], "l2_records_sha256": _digest(l2_records),
                        "l2_sampling_sha256": _l2_sampling_sha(manifest), "l2_failures": errors,
                        "soft_max_bytes": soft_max_bytes, "max_items_per_shard": max_items_per_shard,
                        "suggested_workers": target_workers}
        prior = _reusable_l3_export(l3_manifest_path, cache, l3_binding, stage_inputs)
        if prior is not None:
            return prior

        l3_items: list[dict[str, Any]] = []
        ep_meta: dict[str, Any] = {}
        cached_episodes = 0

        pairs = [(views_by_key[":".join(rec["session_key"])], rec) for rec in l2_records]
        sample_options = {"salt": manifest["sample_salt"], "session_weights": manifest["session_weights"]}
        by_decision = manifest.get("max_decisions") is not None
        if by_decision:
            plan = plan_decision_sample(pairs, max_decisions=manifest["max_decisions"], **sample_options)
        else:
            plan = plan_episode_sample(pairs, max_episodes=manifest["max_episodes"], **sample_options)
        for view, ep, unit_id, cutoff, cands in _selected_l3_units(pairs, plan, by_decision=by_decision):
            group_items = _l3_items(view, ep, cands, unit_id)
            ckey = _digest([max_items_per_shard, soft_max_bytes, unit_id, group_items])
            by_cutoff = dict(group_candidates_by_decision(ep, cands))
            groups = {it["item_id"]: {"candidates": it["candidates"], "valid_turns": it["valid_turns"],
                                      "id_map": _packet_ids(by_cutoff[it["decision_turn"]])}
                      for it in group_items}
            meta = {"target_key": view.target_key, "session_key": view.session_key,
                    "cache_key": ckey, "candidates": cands, "groups": groups}
            if cutoff is not None:
                meta.update(source_ep_uid=ep["ep_uid"], decision_cutoff=cutoff)
            ok = _read_l3_checkpoint(cache, manifest_sha, l3_model, l3_sha, unit_id, meta) is not None
            meta["cached"] = ok
            ep_meta[unit_id] = meta
            if ok:
                cached_episodes += 1
            else:
                l3_items.extend(group_items)
    finally:
        cache.close()

    failed_keys = selected_keys - {tuple(rec["session_key"]) for rec in l2_records}
    l3_manifest = {
        "status": "ready_for_l3",
        "binding": l3_binding,
        **stage_inputs,
        "failed_l2_sessions": [list(key) for key in sorted(failed_keys)],
        "l2_planned_sessions": len(selected_keys),
        "created_at": time.time(),
        "snapshot_manifest_sha256": manifest_sha,
        "l2_judge_model": judge_model,
        "l3_judge_model": l3_model,
        "prompt_sha256": l3_sha,
        "cache_path": manifest["cache_path"],
        "valid_windows": valid_items,
        "total_windows": total_items,
        "complete_sessions": len(l2_records),
        "total_episodes": sum(len(rec["episodes"]) for rec in l2_records),
        "cached_episodes": cached_episodes,
        "scorable_uncached_episodes": len(ep_meta) - cached_episodes,
        "decision_work_items": len(l3_items),
        "sampling_meta": {**manifest["sampling_meta"], "episodes": plan.metadata,
                          "weighted": bool(manifest["sampling_meta"].get("session_weighted") or plan.metadata["weighted"])},
        "episode_weights": plan.episode_weights,
        "ep_meta": ep_meta,
    }
    l3_binding["selection_sha256"] = _l3_selection_sha(l3_manifest)
    l3_manifest["shards"] = _write_shards(odir, l3_items, l3_binding, soft_max_bytes, max_items_per_shard)
    _atomic_write_json(l3_manifest_path, l3_manifest)
    return l3_manifest


@_serialized_stage
def import_l3_and_score(
    snapshot_dir: Path | str,
    output_dir: Path | str,
    *,
    judge_model: str | None = None,
    host_harness: str = "gui_agent",
    execution_mode: str = "host_subagent",
    allow_partial: bool = False,
    install_id_enabled: bool = True,
) -> dict[str, Any]:
    """Validate L3 outputs, checkpoint to SQLite, aggregate scores, render report & privacy-audited submission."""
    odir = Path(output_dir)
    with (odir / "l2_episodes.jsonl").open(encoding="utf-8") as fh:
        l2_records = [json.loads(l) for l in fh if l.strip()]
    l3_manifest = json.loads((odir / "l3_manifest.json").read_text(encoding="utf-8"))
    manifest_sha = l3_manifest["snapshot_manifest_sha256"]
    l2_model = l3_manifest["l2_judge_model"]
    l3_model = judge_model or l3_manifest["l3_judge_model"]
    _, raw_tel, current_sha = load_snapshot_sessions(snapshot_dir)
    binding = l3_manifest.get("binding", {})
    active_l2 = _read_json(odir / "l2_manifest.json")
    if (not binding or not _binding_matches(binding, "l3", l3_model, current_sha, binding["run_id"])
            or active_l2.get("binding", {}).get("run_id") != l3_manifest["l2_run_id"]
            or _digest(l2_records) != l3_manifest["l2_records_sha256"]
            or ("selection_sha256" in binding and (binding["selection_sha256"] != _l3_selection_sha(l3_manifest)
                or l3_manifest["l2_sampling_sha256"] != _l2_sampling_sha(active_l2)))):
        raise ValueError("L3 manifest does not match the active L2 run, inputs, model or prompt; re-export L3.")
    l3_sha = binding["prompt_sha256"]
    orig_items, raw_out, receipt_issues = _read_shards(l3_manifest)
    ep_meta = l3_manifest["ep_meta"]
    cache = SemanticCache(l3_manifest["cache_path"])
    errors: list[dict[str, Any]] = []
    valid_eps = 0
    total_eps = len(ep_meta)
    l3_records: list[dict[str, Any]] = []
    units_by_ep: dict[str, list[tuple[str, dict]]] = {}
    for unit_id, meta in ep_meta.items():
        units_by_ep.setdefault(meta.get("source_ep_uid", unit_id), []).append((unit_id, meta))
    try:
        for rec in l2_records:
            ep_judgements = []
            for ep in rec["episodes"]:
                for unit_id, meta in units_by_ep.get(ep["ep_uid"], ()):
                    point = "decision_cutoff" in meta
                    if meta.get("cached") or point:
                        hit = _read_l3_checkpoint(cache, manifest_sha, l3_model, l3_sha, unit_id, meta)
                        if hit is not None:
                            ep_judgements.append(hit)
                            valid_eps += 1
                            continue
                        if meta.get("cached"):
                            raise ValueError("L3 checkpoint missing or invalid; re-export L3.")

                    checks = []
                    unit_ok = True
                    for iid, group in meta["groups"].items():
                        obj = raw_out.get(iid)
                        if not isinstance(obj, dict):
                            errs = [receipt_issues.get(iid, "missing output")]
                        else:
                            if binding.get("worker_protocol") == _L3_WORKER_PROTOCOL:
                                obj = hydrate_l3_response(obj, group["candidates"])
                            errs = validate_l3_output(obj, group["candidates"], set(group["valid_turns"]))
                        if errs:
                            errors.append({"item_id": iid, "ep_uid": unit_id, "errors": errs})
                            unit_ok = False
                        else:
                            checks.extend(_restore_packet_ids(obj["checks"], group["id_map"]))
                    if not unit_ok:
                        continue
                    finalize_options = {"canonical_candidates": meta["candidates"], "judge_model": l3_model, "p_sha": l3_sha}
                    if point:
                        ep_j = finalize_decision_judgement(ep, meta["decision_cutoff"], checks, **finalize_options)
                    else:
                        ep_j = _finalize_episode_judgement(ep, checks, **finalize_options)
                    final_errors = validate_finalized_checks(ep_j, meta["candidates"], _l3_valid_turns(meta))
                    if final_errors:
                        raise ValueError(f"Inconsistent finalized L3 judgement: {final_errors}")
                    valid_eps += 1
                    cache.put(**_l3_cache_key(manifest_sha, l3_model, l3_sha, meta), payload=ep_j,
                              meta={"execution_mode": execution_mode})
                    ep_judgements.append(ep_j)

            l3_records.append(
                {
                    "snapshot_manifest_sha256": manifest_sha,
                    "l3_rubric_version": L3_RUBRIC_VERSION,
                    "session_key": rec["session_key"],
                    "judge_model": l3_model,
                    "prompt_sha256": l3_sha,
                    "source_blind_spots": rec["source_blind_spots"],
                    "episodes": ep_judgements,
                }
            )
    finally:
        cache.close()

    if errors and not allow_partial:
        retry_specs = _retry_failed(odir / "l3_manifest.json", l3_manifest, errors, orig_items)
        return {
            "status": "needs_retry",
            "valid_episodes": valid_eps,
            "total_episodes": total_eps,
            "errors": errors,
            "retry_shards": retry_specs,
        }

    for rec in l3_records:
        session_weight = active_l2["session_weights"][":".join(rec["session_key"])]
        for ep in rec["episodes"]:
            weight = l3_manifest["episode_weights"][ep["ep_uid"]]
            ep["inclusion_weight"] = weight
            ep["session_inclusion_probability"] = 1.0 / session_weight
            ep["conditional_inclusion_probability"] = session_weight / weight
    _atomic_write_jsonl(odir / "l3_judgements.jsonl", l3_records)

    # Attach canary calibration metadata if present
    canary_path = odir / "canary" / "canary_result.json"
    routing_meta: dict[str, Any] = {
        "host_harness": host_harness,
        "execution_mode": execution_mode,
        "l2_model": l2_model,
        "l3_model": l3_model,
        "calibration_status": "skipped",
    }
    canary_manifest_path = odir / "canary" / "manifest.json"
    if canary_path.is_file() and canary_manifest_path.is_file():
        cdata = json.loads(canary_path.read_text(encoding="utf-8"))
        expected_prompt = {"l2": _gui_prompt_sha("l2"), "l3": l3_sha}
        canary_manifest = _read_json(canary_manifest_path)
        if (cdata.get("run_id") and cdata["run_id"] == canary_manifest.get("run_id")
                and cdata.get("judge_model") == l2_model == l3_model and cdata.get("prompt_sha256") == expected_prompt
                and cdata.get("canary_sha256") == load_canary_suite()[1]):
            routing_meta["calibration_status"] = cdata.get("calibration_status", "uncalibrated")
            routing_meta["l2_canary"] = cdata.get("l2_canary")
            routing_meta["l3_canary"] = cdata.get("l3_canary")


    m_summary = {}
    if raw_tel:
        m1 = raw_tel.get("M1") or {}
        m_summary = {
            "active_days": m1.get("active_days"),
            "sessions_total": (m1.get("session_counts") or {}).get("all_human_sessions_count"),
            "human_turns_total": m1.get("total_human_turns"),
            "priced_subtotal_usd": m1.get("priced_subtotal_usd"),
        }

    sampling_meta = l3_manifest["sampling_meta"]
    sampling_meta["episodes"]["completed_episodes"] = valid_eps
    capture_degraded_override = None
    if isinstance(sampling_meta, dict):
        full_gap = (sampling_meta.get("full_snapshot_gap_stats") or {}).get("gap_ratio")
        if isinstance(full_gap, (int, float)):
            capture_degraded_override = full_gap > CAPTURE_DEGRADED_GAP_RATIO

    failed_l2 = l3_manifest["failed_l2_sessions"]
    failed_l3 = {error["ep_uid"] for error in errors}
    failed_keys = {tuple(key) for key in failed_l2}
    failed_keys.update(tuple(ep_meta[eid]["session_key"]) for eid in failed_l3)
    affected_keys = failed_keys | {tuple(rec["session_key"]) for rec in l2_records
                                   if any(ep.get("evidence_status") == "unscorable_input_limit" for ep in rec["episodes"])}
    planned_sessions = l3_manifest["l2_planned_sessions"]
    execution = {
        "l2_requested_sessions": planned_sessions,
        "l2_completed_sessions": len(l2_records),
        "l2_failed_sessions": len(failed_l2),
        "l2_failure_ratio": len(failed_l2) / planned_sessions if planned_sessions else 0.0,
        "l2_planned_windows": l3_manifest["total_windows"],
        "l2_completed_windows": l3_manifest["valid_windows"],
        "l3_selected_episodes": total_eps,
        "l3_completed_episodes": valid_eps,
        "l3_failed_episodes": len(failed_l3),
        "l3_execution_gap_ratio": len(failed_l3) / total_eps if total_eps else 0.0,
        "affected_sessions": len(affected_keys),
        "gap_ratio": len(affected_keys) / planned_sessions if planned_sessions else 0.0,
    }
    report = aggregate_scores(
        l2_records,
        l3_records,
        manifest_sha256=manifest_sha,
        judge_model=l3_model,
        l2_model=l2_model,
        l3_model=l3_model,
        routing_meta=routing_meta,
        capture_degraded_override=capture_degraded_override,
        m_summary=m_summary,
        episode_weights=l3_manifest["episode_weights"],
        sampling_meta=sampling_meta,
        execution_meta=execution,
    )
    report["failed_sessions"] = [{"session_key": list(key), "stage": "l2", "error": "unresolved L2 windows"}
                                 for key in failed_l2]
    report["failed_episodes"] = [{"session_key": ep_meta[uid]["session_key"], "ep_uid": uid,
                                  "error": "unresolved L3 decision groups",
                                  **{key: ep_meta[uid][key] for key in ("source_ep_uid", "decision_cutoff") if key in ep_meta[uid]}}
                                 for uid in sorted(failed_l3)]
    report["failed_items"] = {"l2": l3_manifest["l2_failures"], "l3": errors}
    report["execution_status"] = "partial" if affected_keys else "completed"
    _atomic_write_json(odir / "score_report.json", report)
    profile_md = render_profile_markdown(report)
    _atomic_replace_text(odir / "profile_v1.md", redact_text(profile_md))

    submission_payload, submission_path = build_and_save_submission(
        odir,
        snapshot_dir=snapshot_dir,
        execution_mode=execution_mode,
        host_harness=host_harness,
        install_id_enabled=install_id_enabled,
    )

    return {
        "status": report["execution_status"],
        "execution_coverage": execution,
        "valid_episodes": valid_eps,
        "total_episodes": total_eps,
        "score_report_path": str(odir / "score_report.json"),
        "profile_md_path": str(odir / "profile_v1.md"),
        "anonymous_submission_path": str(submission_path),
        "submission_preview": render_submission_preview(submission_payload, file_path=submission_path),
        "composite": report["composite"],
        "dimensions": {d: report["dimensions"][d]["raw_score_pct"] for d in ("D1", "D2", "D3", "D4", "D5")},
    }
