"""Inverse-probability scoring of observed choices and coverage-adjusted composite scores."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from pipeline.redaction import redact_data

from . import L2_SPEC_VERSION, L3_RUBRIC_VERSION, SCORING_VERSION
from .schemas import CHECKS, DIMENSIONS, EXCLUDED_ATTRIBUTIONS, VERDICT_POINTS, normalize_target

DIM_MIN_NEFF = 8.0
CHECK_CAP_NEFF = 8.0
GLOBAL_GRADUATION_N = 50
CAPTURE_DEGRADED_GAP_RATIO = 0.30
EXECUTION_DEGRADED_GAP_RATIO = 0.30
_DIM_THRESHOLD_ULPS = 8 * math.ulp(DIM_MIN_NEFF)


def _pct(value: float | None) -> float | None:
    if value is None:
        return None
    return round(value * 100.0, 2)


def _normalize_neff_threshold(neff: float) -> float:
    # JSON carries rounded binary64 aggregates. Preserve the exact boundary across runtimes.
    return DIM_MIN_NEFF if abs(neff - DIM_MIN_NEFF) <= _DIM_THRESHOLD_ULPS else neff


def kish_effective_n(weight_sum: float, weight_sq_sum: float) -> float:
    return _normalize_neff_threshold(weight_sum * weight_sum / weight_sq_sum) if weight_sq_sum else 0.0


def dimension_estimate(checks: list[tuple[float, float]]) -> tuple[float, float | None]:
    """Return effective N and observed score from the nonempty checks in one dimension."""
    if not checks:
        return 0.0, None
    if len(checks) == 1:
        return checks[0]
    alphas = [min(neff, CHECK_CAP_NEFF) for neff, _ in checks]
    alpha_sum = sum(alphas)
    score = sum(alpha * score for alpha, (_, score) in zip(alphas, checks)) / alpha_sum
    if all(neff <= CHECK_CAP_NEFF for neff, _ in checks):
        return _normalize_neff_threshold(alpha_sum), score
    variance = sum(alpha * alpha / neff for alpha, (neff, _) in zip(alphas, checks))
    return _normalize_neff_threshold(alpha_sum * alpha_sum / variance), score


def dimension_status_description(dimension: dict[str, Any]) -> str:
    if dimension.get("source_blind_spot"):
        return "采集盲区"
    neff = dimension.get("effective_n")
    if neff is None:
        return "暂无有效样本"
    return f"样本不足（有效题 {neff:.1f}/{int(DIM_MIN_NEFF)}）"


def aggregate_scores(
    l2_sessions: list[dict],
    l3_sessions: list[dict],
    *,
    manifest_sha256: str = "untracked",
    judge_model: str = "unknown",
    l2_model: str | None = None,
    l3_model: str | None = None,
    routing_meta: dict[str, Any] | None = None,
    capture_degraded_override: bool | None = None,
    m_summary: dict | None = None,
    session_weights: dict[str, float] | None = None,
    episode_weights: dict[str, float] | None = None,
    sampling_meta: dict[str, Any] | None = None,
    execution_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate L2/L3 structured outputs into V1 personal profile and V2 comparable scores."""
    total_turns = 0
    scorable_turns = 0
    gap_turns = 0
    input_limit_turns = 0
    input_limit_sessions = 0
    s0_turns = 0
    stage_counts: dict[str, int] = defaultdict(int)
    blind_spot_sessions = 0
    claude_blind_openings = 0
    project_blind_excluded = {"D1-C1": 0, "D1-C3": 0}
    total_sessions = len(l2_sessions)

    for s in l2_sessions:
        episodes = s.get("episodes") or []
        input_limit_sessions += any(ep.get("evidence_status") == "unscorable_input_limit" for ep in episodes)
        for ep in episodes:
            claude_blind_openings += ep.get("claude_blind_opening_count", 0)
            for cid in project_blind_excluded:
                project_blind_excluded[cid] += ep.get("project_blind_excluded_candidates", {}).get(cid, 0)
            span = max(0, ep["u_end"] - ep["u_start"] + 1)
            total_turns += span
            if ep.get("evidence_status") == "unscorable_evidence_gap":
                gap_turns += span
                stage_counts["unscorable_evidence_gap"] += 1
            elif ep.get("evidence_status") == "unscorable_input_limit":
                input_limit_turns += span
                stage_counts["unscorable_input_limit"] += 1
            else:
                scorable_turns += span
                stage = str(ep.get("stage") or "unknown")
                stage_counts[stage] += 1
                if stage == "S0":
                    s0_turns += span

    check_counts: dict[str, dict[str, int]] = {
        cid: {"strong": 0, "basic": 0, "fail": 0, "excluded_model_only": 0} for cid in CHECKS
    }
    check_weights: dict[str, dict[str, list[float]]] = {
        cid: {verdict: [] for verdict in VERDICT_POINTS}
        for cid in CHECKS
    }
    use_weights = False
    failures_by_check: dict[str, list[dict]] = defaultdict(list)
    examples_by_tier: dict[str, list[dict]] = {"STRONG": [], "BASIC": [], "FAIL": []}
    not_triggered_counts: dict[str, int] = defaultdict(int)

    verdict_rank = {"FAIL": 3, "BASIC": 2, "STRONG": 1}

    for s_l3 in l3_sessions:
        skey = s_l3.get("session_key") or ["unknown", "unknown"]
        skey_str = f"{skey[0]}:{skey[1]}" if isinstance(skey, (list, tuple)) and len(skey) >= 2 else str(skey)
        if "d5_projects_or_custom_instructions_not_in_export" in (s_l3.get("source_blind_spots") or []):
            blind_spot_sessions += 1
        for ep in s_l3.get("episodes") or []:
            ep_uid = ep.get("ep_uid")
            if episode_weights is not None and any(ep.get(k) for k in ("checks", "not_triggered", "excluded_model_only")):
                sw = float(episode_weights[ep_uid])
            else:
                sw = float(ep.get("inclusion_weight", (session_weights or {}).get(skey_str, 1.0)))
            if not math.isfinite(sw) or sw <= 0:
                raise ValueError("Invalid episode inclusion weight")
            use_weights |= sw != 1.0
            for nt in ep.get("not_triggered") or []:
                not_triggered_counts[nt["check_id"]] += 1
            for ex in ep.get("excluded_model_only") or []:
                if ex.get("check_id") in CHECKS:
                    check_counts[ex["check_id"]]["excluded_model_only"] += 1

            # Deduplicate identical (check_id, normalized_target) within one episode.
            seen_ep: dict[tuple[str, str], dict] = {}
            for chk in ep.get("checks") or []:
                cid = chk.get("check_id")
                verdict = chk.get("verdict")
                if cid not in CHECKS:
                    continue
                # Hard attribution guard: never credit or penalize model-only/upstream actions!
                if verdict == "EXCLUDED_MODEL_ONLY" or chk.get("actor_attribution") in EXCLUDED_ATTRIBUTIONS:
                    check_counts[cid]["excluded_model_only"] += 1
                    continue
                # Backward compatibility if legacy PASS appears in synthetic fixtures.
                if verdict == "PASS":
                    verdict = "STRONG"
                if verdict not in VERDICT_POINTS:
                    continue
                k = (cid, chk.get("candidate_id") or normalize_target(str(chk.get("target") or "")))
                if k not in seen_ep or verdict_rank[verdict] > verdict_rank[seen_ep[k]["verdict"]]:
                    seen_ep[k] = {**chk, "verdict": verdict}

            for (cid, _t), chk in seen_ep.items():
                v = chk["verdict"]
                check_weights[cid][v].append(sw)
                check_counts[cid][v.lower()] += 1
                if v == "FAIL":
                    failures_by_check[cid].append(
                        {
                            "session_key": skey,
                            "ep_uid": ep_uid,
                            "target": chk.get("target"),
                            "evidence_turns": chk.get("evidence_turns") or [],
                            "reason": chk.get("reason") or "",
                        }
                    )
                if len(examples_by_tier[v]) < 12:
                    examples_by_tier[v].append(
                        {
                            "check_id": cid,
                            "ep_uid": ep_uid,
                            "target": chk.get("target"),
                            "evidence_turns": chk.get("evidence_turns") or [],
                            "quote": chk.get("evidence_quote") or "",
                            "reason": chk.get("reason") or "",
                        }
                    )

    # Check-level metrics (unweighted when proportional/full; exact Horvitz-Thompson ratio when weighted).
    check_summary: dict[str, dict] = {}
    for cid, meta in CHECKS.items():
        st = check_counts[cid]["strong"]
        ba = check_counts[cid]["basic"]
        fa = check_counts[cid]["fail"]
        n = st + ba + fa
        weights = check_weights[cid]
        weighted_strong, weighted_basic, weighted_fail = (math.fsum(weights[k]) for k in ("STRONG", "BASIC", "FAIL"))
        wsum = weighted_strong + weighted_basic + weighted_fail
        qsum = math.fsum(weight * weight for bucket in weights.values() for weight in bucket)
        points = weighted_strong + weighted_basic * 0.5
        score = points / wsum if wsum else None
        strong_rate = weighted_strong / wsum if wsum else None
        non_fail_rate = (weighted_strong + weighted_basic) / wsum if wsum else None
        check_summary[cid] = {
            "dimension": meta["dimension"],
            "name": meta["name"],
            "strong": st,
            "basic": ba,
            "fail": fa,
            "n": n,
            "estimated_points_total": points,
            "estimated_valid_total": wsum,
            "weighted_strong": weighted_strong,
            "weighted_basic": weighted_basic,
            "weighted_fail": weighted_fail,
            "weight_sq_sum": qsum,
            "effective_n": kish_effective_n(wsum, qsum),
            "score": score,
            "score_pct": _pct(score),
            "strong_rate_pct": _pct(strong_rate),
            "non_fail_rate_pct": _pct(non_fail_rate),
            "excluded_model_only": check_counts[cid]["excluded_model_only"],
            "not_triggered_count": not_triggered_counts.get(cid, 0),
        }

    # Subcheck influence is capped, while its precision determines the dimension's effective N.
    all_web_blind_spot = total_sessions > 0 and blind_spot_sessions == total_sessions
    dim_raw: dict[str, dict] = {}
    for dim_id, meta in DIMENSIONS.items():
        cids = meta["checks"]
        st_sum = sum(check_summary[c]["strong"] for c in cids)
        ba_sum = sum(check_summary[c]["basic"] for c in cids)
        fa_sum = sum(check_summary[c]["fail"] for c in cids)
        n_sum = st_sum + ba_sum + fa_sum
        ex_sum = sum(check_summary[c]["excluded_model_only"] for c in cids)
        neff, observed_score = dimension_estimate([
            (check_summary[c]["effective_n"], check_summary[c]["score"])
            for c in cids if check_summary[c]["effective_n"] > 0
        ])
        blind_spot = dim_id == "D5" and all_web_blind_spot and n_sum == 0
        reliable = not blind_spot and neff >= DIM_MIN_NEFF
        raw_score = observed_score if reliable else None
        credit_score = None
        if not blind_spot:
            credit_score = 0.0 if observed_score is None else observed_score * min(1.0, neff / DIM_MIN_NEFF)
        dimension = {
            "dimension": dim_id,
            "name": meta["name"],
            "en_name": meta["en_name"],
            "passive": meta["passive"],
            "strong": st_sum,
            "basic": ba_sum,
            "fail": fa_sum,
            "n": n_sum,
            "excluded_model_only": ex_sum,
            "effective_n": neff,
            "is_reliable": reliable,
            "raw_score": raw_score,
            "raw_score_pct": _pct(raw_score),
            "effective_score": raw_score,
            "effective_score_pct": _pct(raw_score),
            "observed_score_pct": _pct(observed_score),
            "credit_score": credit_score,
            "credit_score_pct": _pct(credit_score),
            "source_blind_spot": blind_spot,
            "checks": {c: check_summary[c] for c in cids},
        }
        dimension["display"] = (dimension_status_description(dimension) if raw_score is None
                                else f"{100 * raw_score:.1f}%（高阶{st_sum} / 及格{ba_sum} / 失败{fa_sum}）")
        dim_raw[dim_id] = dimension

    missing = [dim for dim, info in dim_raw.items() if not info["is_reliable"]]
    reliable_dimensions_count = len(DIMENSIONS) - len(missing)
    blind_spots = [dim for dim, info in dim_raw.items() if info["source_blind_spot"]]
    credits = [info["credit_score"] for info in dim_raw.values() if not info["source_blind_spot"]]
    total_valid_checks = sum(d["n"] for d in dim_raw.values())
    total_excluded_model = sum(d["excluded_model_only"] for d in dim_raw.values())
    sample_gap_ratio = gap_turns / total_turns if total_turns else 0.0
    gap_ratio = ((sampling_meta or {}).get("full_snapshot_gap_stats") or {}).get("gap_ratio", sample_gap_ratio)
    capture_degraded = capture_degraded_override if capture_degraded_override is not None else gap_ratio > CAPTURE_DEGRADED_GAP_RATIO
    execution = dict(execution_meta or {})
    l2_requested = execution.get("l2_requested_sessions") or 0
    l2_failed = execution.get("l2_failed_sessions") or 0
    l2_failure_ratio = l2_failed / l2_requested if l2_requested else 0.0
    l3_failure_ratio = execution.get("l3_execution_gap_ratio") or 0.0
    execution_degraded = max(l2_failure_ratio, l3_failure_ratio) > EXECUTION_DEGRADED_GAP_RATIO
    s_final = None
    if capture_degraded:
        graduation_status = "capture_degraded_unscored"
    elif execution_degraded:
        graduation_status = "execution_degraded_unscored"
    elif total_valid_checks == 0 or not credits:
        graduation_status = "no_valid_checks"
    else:
        s_final = sum(credits) / len(credits)
        graduation_status = ("graduated" if not missing and total_valid_checks >= GLOBAL_GRADUATION_N
                             else "provisional_partial_coverage")

    weaknesses = []
    for cid, cinfo in check_summary.items():
        if cinfo["fail"] > 0:
            weaknesses.append(
                {
                    "check_id": cid,
                    "dimension": cinfo["dimension"],
                    "name": cinfo["name"],
                    "fail_count": cinfo["fail"],
                    "basic_count": cinfo["basic"],
                    "strong_count": cinfo["strong"],
                    "n": cinfo["n"],
                    "score_pct": cinfo["score_pct"],
                    "sample_cases": failures_by_check[cid][:3],
                }
            )
    weaknesses.sort(key=lambda w: (-w["fail_count"], w["score_pct"] or 0.0))

    resolved_l2 = l2_model or judge_model
    resolved_l3 = l3_model or judge_model
    display_judge = (
        resolved_l3
        if resolved_l2 == resolved_l3
        else f"L2={resolved_l2} / L3={resolved_l3}"
    )

    out = {
        "scoring_version": SCORING_VERSION,
        "l2_spec_version": L2_SPEC_VERSION,
        "l3_rubric_version": L3_RUBRIC_VERSION,
        "snapshot_manifest_sha256": manifest_sha256,
        "judge_model": display_judge,
        "l2_model": resolved_l2,
        "l3_model": resolved_l3,
        "verdict_scale": {"STRONG": 1.0, "BASIC": 0.5, "FAIL": 0.0},
        "coverage": {
            "sessions_evaluated": total_sessions,
            "total_turns": total_turns,
            "scorable_turns": scorable_turns,
            "s0_turns": s0_turns,
            "unscorable_evidence_gap_turns": gap_turns,
            "input_limit_turns": input_limit_turns,
            "input_limit_sessions": input_limit_sessions,
            "evidence_gap_ratio": gap_ratio,
            "segmented_turn_gap_ratio": round(sample_gap_ratio, 4),
            "episode_stage_counts": dict(stage_counts),
            "d5_blind_spot_sessions": blind_spot_sessions,
            "claude_blind_openings": claude_blind_openings,
            "project_blind_excluded_candidates": project_blind_excluded,
            "excluded_model_only_checks": total_excluded_model,
            "capture_degraded": capture_degraded,
            "execution_degraded": execution_degraded,
        },
        "dimensions": dim_raw,
        "checks": check_summary,
        "composite": {
            "total_valid_checks": total_valid_checks,
            "total_strong": sum(dim_raw[d]["strong"] for d in ("D1", "D2", "D3", "D4", "D5")),
            "total_basic": sum(dim_raw[d]["basic"] for d in ("D1", "D2", "D3", "D4", "D5")),
            "total_fail": sum(dim_raw[d]["fail"] for d in ("D1", "D2", "D3", "D4", "D5")),
            "graduation_threshold": GLOBAL_GRADUATION_N,
            "missing_dimensions": missing,
            "reliable_dimensions_count": reliable_dimensions_count,
            "blind_spot_dimensions": blind_spots,
            "graduation_status": graduation_status,
            "raw_score": s_final,
            "raw_score_pct": _pct(s_final),
            "final_score": s_final,
            "final_score_pct": _pct(s_final),
            "weight_policy": "equal_non_blind_dimensions_with_coverage_credit",
        },
        "top_weaknesses": weaknesses[:6],
        "tier_examples": examples_by_tier,
        "m_layer_context": m_summary or {},
    }
    if routing_meta is not None:
        out["routing"] = routing_meta
    if sampling_meta is not None:
        out["sampling"] = sampling_meta
    if execution_meta is not None:
        out["coverage"]["execution"] = {**execution, "l2_failure_ratio": l2_failure_ratio}
    if use_weights:
        out["composite"]["horvitz_thompson_weighted"] = True
    return out


def graduation_description(comp):
    status = comp.get("graduation_status")
    if status == "capture_degraded_unscored":
        return "全量快照的日志采集缺口超过 30%。"
    if status == "execution_degraded_unscored":
        return "L2 或 L3 的执行失败率超过 30%。"
    if status == "no_valid_checks":
        return "暂无可计入综合分的有效判定。"
    if status == "provisional_partial_coverage":
        coverage = f"覆盖进度折算，独立出分 {comp['reliable_dimensions_count']}/5 维，有效判定 {comp['total_valid_checks']} 题。"
        if comp["blind_spot_dimensions"]:
            coverage += "采集盲区：" + "、".join(comp["blind_spot_dimensions"]) + "。"
        return coverage
    if status == "insufficient_dimension_coverage":
        return "维度覆盖不足，缺少 " + "、".join(comp["missing_dimensions"]) + " 的有效观测。"
    if status == "insufficient_valid_checks":
        return f"有效判定 {comp['total_valid_checks']} 题，毕业需要 {GLOBAL_GRADUATION_N} 题。"
    return "见单维得分与覆盖。"


def sampling_description(report):
    sampling = report.get("sampling") or {}
    episodes = sampling.get("episodes") or {}
    if not episodes:
        return ""
    execution = report.get("coverage", {}).get("execution", {})
    completed = execution.get("l3_completed_episodes", episodes.get("completed_episodes", 0))
    scanned = sampling.get("total_snapshot_sessions", sampling.get("total_input_sessions", sampling.get("sampled_sessions", 0)))
    unit = "决策点" if episodes.get("unit") == "decision_point" else "工作弧"
    lines = [f"全量扫描 {scanned} 场，L2 完成切分 {report['coverage']['sessions_evaluated']} 场。"]
    if episodes.get("unit") != "decision_point":
        lines.append(f"L2 共切出 {episodes['total_episodes']} 个工作弧。")
    lines.append(f"可评{unit} {episodes['eligible_episodes']} 个，"
                 f"L3 抽中 {episodes['selected_episodes']} 个，完成 {completed} 个。")
    dims = episodes.get("dimension_coverage", {})
    if dims:
        lines.append(f"各维抽中/可评{unit}：" + "、".join(
            f"{d} {v['selected']}/{v['eligible']}" for d, v in dims.items()) + "。")
    if report["coverage"].get("input_limit_turns"):
        lines.append(f"完整单轮输入超限 {report['coverage']['input_limit_turns']} 轮。")
    if execution.get("l2_failed_sessions") or execution.get("l3_failed_episodes"):
        lines.append(f"执行缺口：L2 失败 {execution.get('l2_failed_sessions', 0)} 场，"
                     f"L3 失败 {execution.get('l3_failed_episodes', 0)} 个{unit}。")
    return " ".join(lines)


def sampling_design_label(report: dict[str, Any]) -> str:
    sampling = report.get("sampling")
    version = sampling.get("sampling_design_version") if isinstance(sampling, dict) else None
    return f"抽样口径 v{version}" if type(version) is int and version > 0 else "抽样口径未记录"


def render_profile_markdown(report: dict[str, Any]) -> str:
    """Render the observed dimension scores and the applicable graduation status."""
    report = redact_data(report)
    comp = report["composite"]
    cov = report["coverage"]
    routing = report.get("routing") or {}
    cal_status = routing.get("calibration_status")
    cal_suffix = f"（校准状态：`{cal_status}`）" if cal_status else ""
    sampling_line = sampling_description(report)
    lines = [
        "# else human bench · 个人五维 AI 协作体检表（V1 · 三档制）",
        "",
        f"- **评估口径**：L2 v{report['l2_spec_version']} / L3 v{report['l3_rubric_version']} / 计分 v{report['scoring_version']} / {sampling_design_label(report)}（`高阶=1.0 / 及格=0.5 / 失败=0.0`，纯模型行为隔离不进分母）",
        f"- **评判模型**：`{report['judge_model']}`{cal_suffix}",
        f"- **覆盖范围**：{cov['sessions_evaluated']} 场会话，{cov['total_turns']} 轮（可读 {cov['scorable_turns']} 轮，物理缺日志隔离 {cov['unscorable_evidence_gap_turns']} 轮，有效考题 `N = {comp['total_valid_checks']}`，隔离纯模型代考 `{cov['excluded_model_only_checks']}` 题）",
    ]
    if cov.get("input_limit_turns") and not sampling_line:
        lines.append(f"- 完整单轮输入超过宿主上限：{cov['input_limit_turns']} 轮未评分。完整的脱敏文本保留于本地快照，L2 记录含实测长度。")
    if cov.get("claude_blind_openings"):
        excluded = cov["project_blind_excluded_candidates"]
        lines.append(f"- Claude 开场语境有采集盲区 {cov['claude_blind_openings']} 轮。"
                     f"按来源证据排除 D1-C1 {excluded['D1-C1']} 个、D1-C3 {excluded['D1-C3']} 个候选；"
                     "仅统计 L2 实际提出且被过滤的机会。")
    if sampling_line:
        lines.append(sampling_line)
    lines.extend([
        "",
        "## 一、五维能力画像",
        "",
        "| 维度 | 名称 | 展示读数 | 高阶 / 及格 / 失败（总） | 说明 |",
        "|---|---|---|---:|---|",
    ])
    for dim_id in ("D1", "D2", "D3", "D4", "D5"):
        d = report["dimensions"][dim_id]
        note = ""
        if d.get("source_blind_spot"):
            note = "导出物理不含自定义规范/项目，不扣分"
        elif d.get("excluded_model_only"):
            note = f"已隔离 {d['excluded_model_only']} 次纯模型行为"
        lines.append(
            f"| **{dim_id}** | {d['name']} | **{d['display']}** | {d['strong']} / {d['basic']} / {d['fail']}（{d['n']}） | {note} |"
        )

    lines.extend(["", "## 二、综合参考分与覆盖进度", ""])
    if comp["final_score_pct"] is None:
        lines.append(f"- 综合分暂缺。{graduation_description(comp)}")
    elif comp["graduation_status"] == "graduated":
        lines.append(f"- 五维等权综合分 **{comp['final_score_pct']:.2f}%**，已毕业。")
    else:
        lines.append(f"- 综合参考分 **{comp['final_score_pct']:.2f}%**。{graduation_description(comp)}")

    if report["top_weaknesses"]:
        lines.extend(["", "## 三、主要短板与可复核证据", ""])
        for w in report["top_weaknesses"]:
            lines.append(
                f"- **{w['check_id']} {w['name']}**（得分 `{w['score_pct']:.1f}%`｜高阶 {w['strong_count']} / 及格 {w['basic_count']} / 失败 {w['fail_count']}）"
            )
            for case in w["sample_cases"][:2]:
                lines.append(
                    f"  - `{case['ep_uid']}` 轮次 {case['evidence_turns']}（对象：`{case['target']}`）：{case['reason']}"
                )

    return "\n".join(lines) + "\n"
