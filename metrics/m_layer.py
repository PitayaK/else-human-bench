"""Pure, offline M telemetry for cleaned canonical human sessions."""
from collections import Counter, defaultdict
from pathlib import Path
from pipeline.timezone_data import load_timezone

from .activity import breadth, concurrency, leverage
from .assets import assets
from .evidence import session_steps, tool_history_complete
from .facts import instant, outcome, ratio
from .run_steps import run_exclusion_reason, run_statistics
from .usage import UNPRICED_REASON_LABELS, tokens

DEPTH_BINS = ("turn_1", "turn_2_5", "turn_6_20", "turn_21_plus")
METRICS_REVISION = 4
DOMAIN_LABELS = {"backend_code": "后端代码", "frontend_ui": "前端界面", "docs_content": "文档内容",
                 "config_scripts": "配置脚本", "data_tables": "数据表格", "media_design": "视觉音视频",
                 "other": "其他文件"}


def investment(sessions, substantive, tz, pricing):
    def active_dates(group):
        return {instant(t["timestamp"]).astimezone(tz).date() for s in group for t in s["turns"] if t["timestamp"]}
    days = sorted(active_dates(sessions))
    by_client = defaultdict(lambda: {"all_human_sessions_count": 0, "substantive_sessions_count": 0,
                                    "multi_turn_substantive_count": 0, "human_turns": 0})
    depth = Counter()
    states = Counter()
    tools = Counter()
    unassigned = 0
    delegated = Counter()
    delegated_usage = []
    for s in sessions:
        n = len(s["turns"])
        by_client[s["client"]]["all_human_sessions_count"] += 1
        by_client[s["client"]]["human_turns"] += n
        depth[DEPTH_BINS[0 if n == 1 else 1 if n <= 5 else 2 if n <= 20 else 3]] += 1
        steps = list(session_steps(s))
        states.update(outcome(step) for step in steps)
        if steps:
            tools["present"] += 1
        elif all(tool_history_complete(t) for t in s["turns"]):
            tools["absent"] += 1
        else:
            tools["unknown"] += 1
        unassigned += len(s.get("unassigned_steps", []))
        for t in s["turns"]:
            for child in t.get("delegated_executions", []):
                delegated["children"] += 1
                delegated["observed_child_calls"] += len(child.get("steps", []))
                child_usage = child.get("usage") or {}
                if child_usage.get("is_observed"):
                    delegated_usage.append({"client": child["client"], "session_id": child["session_id"],
                                            "parent_client": s["client"], "parent_session_id": s["session_id"],
                                            "native_tokens": child_usage.get("total_tokens"),
                                            "accounting": child.get("usage_accounting", "unreconciled")})
    for s in substantive:
        group = by_client[s["client"]]
        group["substantive_sessions_count"] += 1
        group["multi_turn_substantive_count"] += len(s["turns"]) >= 2
    usage = tokens(sessions, pricing)
    return {
        "active_days": len(days), "substantive_active_days": len(active_dates(substantive)),
        "active_span": [days[0].isoformat(), days[-1].isoformat()] if days else [],
        "session_start_days": len({instant(s["started_at"]).astimezone(tz).date() for s in sessions}),
        "session_counts": {"all_human_sessions_count": len(sessions), "substantive_sessions_count": len(substantive),
                           "multi_turn_substantive_count": sum(c["multi_turn_substantive_count"] for c in by_client.values()),
                           "by_client": dict(sorted(by_client.items()))},
        "total_human_turns": sum(len(s["turns"]) for s in sessions),
        "tool_use": {"sessions_with_calls": tools["present"], "sessions_without_calls": tools["absent"],
                     "sessions_unknown": tools["unknown"], "denominator": tools["present"]+tools["absent"],
                     "ratio": ratio(tools["present"], tools["present"]+tools["absent"])},
        "steps_unassigned_to_turn": unassigned,
        "delegated_execution_evidence": {**delegated, "native_usage_records": delegated_usage},
        "session_depth_distribution": {key: {"count": depth[key], "ratio": ratio(depth[key], len(sessions))} for key in DEPTH_BINS},
        "total_successful_steps": states["success"], "error_steps": states["error"],
        "steps_without_outcome": states["unknown"], "attempted_steps": sum(states.values()),
        "token_usage": usage, "priced_subtotal_usd": usage["total"]["priced_subtotal_usd"],
        "method": "自然日按人类实际发言所在时区日期去重；另列会话启动日计数。单轮会话进入全部会话。总步骤逐工具调用计数，成功须有结果证据。",
    }


def percent(value):
    return round(100 * value, 1) if value is not None else None


def run_card(record):
    if "exact" in record:
        exact = record["exact"]
        partial = record["positive_lower_bound"]
        avg = exact["mean_observed_steps_per_input"]
        return {
            "完整运行的每条真人输入平均步数": round(avg, 2) if avg is not None else None,
            "完整运行的步数中位数": exact["median_observed_steps_per_run"],
            "完整运行的最多步数": exact["max_observed_steps_per_run"],
            "完整运行数": exact["runs"], "完整运行中的真人输入数": exact["human_inputs"],
            "其中确认零步的运行数": record["confirmed_zero"]["runs"],
            "仅有步数下限的运行数": partial["runs"], "这些运行至少执行的总步数": partial["observed_steps"],
            "无执行记录且步数未知的运行数": record["unknown"]["runs"],
        }
    # Older snapshots only counted runs with at least one visible execution.
    average = record["mean_observed_steps_per_input"]
    return {"旧口径下有执行记录的运行中每条输入平均步数": round(average, 2) if average is not None else None,
            "一次运行的步数中位数": record["median_observed_steps_per_run"],
            "一次运行最多观测到的步数": record["max_observed_steps_per_run"],
            "纳入的运行数": record["runs"], "纳入的真人输入数": record["human_inputs"]}


def summary(raw):
    m1, m2, m3, m4, m5 = (raw[k] for k in ("M1", "M2", "M3", "M4", "M5"))
    maximum = m2["max_steps_turn"] or {}
    maintenance = m5["asset_maintenance_count"]
    close = m5["codify_to_reuse_conversion"]
    instructions = {"可精确归属的单条输入步数中位数": m2["step_count"]["median"],
                    "步数可判轮数": m2["step_count"]["n"], "单条输入最多可核实步数": maximum.get("step_count")}
    if "native_runs" in m2:
        native = m2["native_runs"]
        instructions = {**run_card(native["total"]),
                        "分客户端": {k:run_card(v) for k,v in native["by_client"].items()
                                  if v["runs"] or v.get("unknown", {}).get("runs")}}
        if "exact" in native["total"]:
            scope = native["coverage"]["overall"]
            exact_inputs = native["total"]["exact"]["human_inputs"]
            instructions.update({"完整运行覆盖真人输入占比（%）": percent(ratio(exact_inputs, scope["human_inputs"])),
                               "全部真人输入数": scope["human_inputs"],
                               "无法定位到运行的真人输入数": scope["inputs_without_proven_run"],
                               "落在跨窗口运行中的真人输入数": scope["inputs_in_window_partial_runs"],
                               "共享历史去重后运行不全的真人输入数": scope.get("inputs_in_dedup_partial_runs", 0)})
        excluded = {}
        for client, coverage in native["coverage"]["by_client"].items():
            if client in instructions["分客户端"]:
                continue
            excluded.setdefault(run_exclusion_reason(coverage), []).append(client)
        if excluded:
            instructions["未纳入运行计步的客户端"] = excluded
    token_usage = m1["token_usage"]
    coverage = token_usage["coverage"]
    usage_scale = {
        "实际观测首末日期": m1["active_span"], "活跃天数": m1["active_days"],
        "与助手的会话数": m1["session_counts"]["all_human_sessions_count"],
        "人类发言轮数": m1["total_human_turns"],
        "工具使用会话数": {"确认使用": m1["tool_use"]["sessions_with_calls"],
                          "确认未用": m1["tool_use"]["sessions_without_calls"],
                          "记录不足": m1["tool_use"]["sessions_unknown"]},
        "已记录的总 Token": token_usage["total"]["total_tokens"],
        "已定价部分估算金额（美元）": m1["priced_subtotal_usd"],
        "计价口径": ("使用时的原厂标准在线 API 美元价" if token_usage["pricing_catalog"]["method"] == "native-api-historical-usd-v1"
                    else "指定快照的公开美元价"),
        "公开价表日期": token_usage["pricing_catalog"]["as_of"],
        "已定价的原生 Token": token_usage["total"]["priced_tokens"],
        "未定价的原生 Token": token_usage["total"]["unpriced_tokens"],
        "已定价占已记录 Token 的百分比": percent(ratio(token_usage["total"]["priced_tokens"], token_usage["total"]["total_tokens"] or 0)),
        "用量覆盖": f'{coverage["sessions_total"]} 个会话中，{coverage["sessions_with_observed_usage"]} 个有用量记录，'
                    f'{coverage["sessions_with_session_only_usage"]} 个只有会话总量。'
                    f'{coverage["total_turns"]} 条真人输入中，{coverage["observed_turns"]} 条可定位到本轮用量。',
    }
    unpriced = Counter()
    for reason, n in token_usage["total"].get("unpriced_reasons", {}).items():
        unpriced[reason.partition(":")[0]] += n
    if unpriced:
        reason, n = unpriced.most_common(1)[0]
        usage_scale["首要未定价原因"] = {"原因": UNPRICED_REASON_LABELS.get(reason, reason), "原生 Token": n}
    if "metrics_revision" in raw:
        usage_scale["M 统计口径版本"] = raw["metrics_revision"]
    methods = m5["skill_and_script_reuse"]
    assets_summary = {"维护的独立材料数": maintenance["unique_paths"], "材料写入次数": maintenance["file_write_operations"],
                      "有实际方法调用的会话数": methods["sessions"]}
    if "human_requested_and_observed_sessions" in methods:
        assets_summary["其中有同轮真人明确指定且实际调用的会话数"] = methods["human_requested_and_observed_sessions"]
        assets_summary["至少一次方法调用的发起者未知的会话数"] = methods["receipt_sessions_by_initiator"]["unknown"]
    assets_summary.update({
        "有显式接续的会话数": m5["cross_session_handoff_ratio"]["sessions"],
        "后来被其他会话读取或调用的独立材料数": close["unique_reused_paths"],
        "可见后续中未观察到再次使用的材料数": close["no_read_in_visible_followup"],
        "后续观察不足的材料数": close["insufficient_followup"],
    })
    return {
        "使用规模": usage_scale,
        "指令与执行": instructions,
        "项目与文件": {"不同工作目录或客户端工作区数": m3["workspaces_count"],
                       "至少三场会话使用的目录或工作区数": m3["repeated_workspaces_count"],
                       "无法确定工作目录或工作区的会话数": m3["sessions_without_workspace"],
                       "各类材料发生修改的会话数": {DOMAIN_LABELS[k]: n for k,n in m3["material_session_counts"].items()}},
        "并行工作": {"人类交错推进的会话占比（%）": percent(m4["interleaved_session_ratio"]),
                     "并行时通常同时执行的会话数": m4["typical_concurrent_agents"],
                     "具备可观测执行区间的会话数": m4["sessions_with_execution_intervals"]},
        "积累与复用": assets_summary,
    }


def compute(sessions, *, timezone="Asia/Shanghai", home=None, pricing=None):
    """Compute deterministic JSON-ready raw and public results without mutating the input.

    Window slicing, squashing shared fork prefixes, picking precise source copies
    and determining the substantive flag belong to L1.
    """
    ordered = sorted(sessions, key=lambda s: (instant(s["started_at"]), s["client"], s["session_id"]))
    substantive = [s for s in ordered if s["has_substantive_execution"]]
    home = str(Path.home() if home is None else home)
    m2 = leverage(ordered)
    m2["native_runs"] = run_statistics(ordered)
    raw = {
        "metrics_revision": METRICS_REVISION,
        "M1": investment(ordered, substantive, load_timezone(timezone), pricing),
        "M2": m2, "M3": breadth(ordered, home),
        "M4": concurrency(ordered), "M5": assets(ordered, home),
    }
    return raw, summary(raw)
