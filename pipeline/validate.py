"""Input-independent accounting checks and a personal run receipt."""
from collections import Counter
from decimal import Decimal, ROUND_HALF_EVEN
from .inputs import CODEX_SOURCE_LABELS


def _check(name, observed, expected):
    return {"name":name, "observed":observed, "expected":expected, "passed":observed == expected}


def verify_l1(sessions, audit):
    events = [t["event_id"] for s in sessions for t in s["turns"]]
    context_ids = set(events) | {t["event_id"] for s in sessions for t in s.get("context_only_turns", [])}
    return [
        _check("每个客户端内的会话 ID 唯一", len({(s["client"], s["session_id"]) for s in sessions}), len(sessions)),
        _check("去重前的人类轮次 = 保留轮次 + 共享轮次", audit["candidate_human_turns_in_window"],
               len(events) + sum(d["shared_turns_in_window"] for d in audit["dedup_decisions"])),
        _check("Claude 独立用量消息 = 已归属 + 无法归属",
               audit["claude_usage_ids_owned"] + audit["claude_usage_ids_without_retained_owner"],
               audit["claude_usage_ids_before_fork_dedup"]),
        _check("每个统计主体有唯一事件 ID", len(set(events)), len(events)),
        _check("所有分支上下文引用可定位", sum(item["event_id"] not in context_ids
               for s in sessions for item in s.get("context_path", [])), 0),
    ]


def verify(sessions, audit, raw):
    from metrics.evidence import is_execution, session_steps
    l1_checks = verify_l1(sessions, audit)
    checks = l1_checks[:3]
    def equal(name, measured, expected):
        checks.append(_check(name, measured, expected))
    m1, m2, m3, m4, m5 = (raw["M"+str(i)] for i in range(1, 6))
    totals = m1["session_counts"]
    all_n = totals["all_human_sessions_count"]
    equal("四档会话数之和 = 全部人类会话数", sum(v["count"] for v in m1["session_depth_distribution"].values()), all_n)
    equal("各客户端人类会话数之和 = 统一会话条数",
          sum(v["all_human_sessions_count"] for v in totals["by_client"].values()), len(sessions))
    singles = [s for s in sessions if len(s["turns"]) == 1]
    equal("全部单轮会话进入一轮档", m1["session_depth_distribution"]["turn_1"]["count"], len(singles))
    equal("尝试步骤 = 成功 + 报错 + 未知结果", sum(1 for s in sessions for _ in session_steps(s)),
          m1["total_successful_steps"] + m1["error_steps"] + m1["steps_without_outcome"])
    tools = m1["tool_use"]
    equal("已见工具、可确认无调用、工具未知覆盖全部会话",
          tools["sessions_with_calls"] + tools["sessions_without_calls"] + tools["sessions_unknown"], all_n)
    checks.extend(l1_checks[3:])
    tokens = m1["token_usage"]
    total = tokens["total"]["total_tokens"]
    observed = [r["total_tokens"] for r in tokens["by_client"].values() if r["total_tokens"] is not None]
    equal("各已观测客户端 token 之和 = 已观测总量", sum(observed) if observed else None, total)
    measured = tokens["coverage"]
    equal("每个会话的用量覆盖状态可核对", measured["sessions_with_observed_usage"] + measured["sessions_without_observed_usage"], all_n)
    priced = tokens["total"]["priced_tokens"]
    unpriced = tokens["total"]["unpriced_tokens"]
    equal("已定价与未定价原生 token 之和 = 已观测用量", priced + unpriced, total or 0)
    equal("各模型未定价原因可复算", sum(sum(r["unpriced_reasons"].values()) for r in tokens["by_model"]), unpriced)
    charges = [line for row in tokens["by_model"] for line in row["charges"]]
    equal("各模型单价明细覆盖全部已定价 token", sum(line["native_tokens"] for line in charges), priced)
    cost = sum((Decimal(line["usd_per_token"]) * line["native_tokens"] for line in charges), Decimal(0))
    amount = float(cost.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)) if priced or total == 0 else None
    equal("各模型用量乘对应单价可复算估算小计", m1["priced_subtotal_usd"], amount)
    equal("客户端金额按未舍入值汇总后等于模型明细总值",
          str(sum((Decimal(r["usd_before_rounding"] or 0) for r in tokens["by_client"].values()), Decimal(0)).normalize()),
          str(cost.normalize()))
    for client, r in sorted(tokens["by_client"].items()):
        if r["total_tokens"] is not None:
            equal(client+" 的精确分项加未拆分用量 = 客户端总量",
                  sum((r["exact_split_tokens"] or {}).values()) + r["aggregate_only_tokens"], r["total_tokens"])
    equal("执行轮含全部真人会话中的执行类调用",
          m2["tool_active_turns"], sum(any(is_execution(step) for step in t["steps"]) for s in sessions for t in s["turns"]))
    equal("准确步数和步数下限覆盖全部执行轮", m2["step_count"]["n"] + m2["coverage"]["step_count_lower_bounds"], m2["tool_active_turns"])
    if "native_runs" in m2:
        runs = m2["native_runs"]
        total = runs["total"]
        coverage = runs["coverage"]["overall"]
        equal("已辨认运行中的真人提交数可从独立事件复算", total["human_inputs"] + total["unknown"]["human_inputs"],
              sum(len(row["human_turns"]) for row in runs["runs"]))
        equal("按运行合计的执行步骤等于已归单条及仅归运行的步骤",
              total["observed_steps"], total["individually_assigned_steps"] + total["run_only_steps"])
        equal("按运行计步及各项排除可还原全部执行调用记录", coverage["execution_call_records"],
              total["observed_steps"] + sum(coverage.get(k,0) for k in (
                  "duplicate_execution_records", "steps_without_proven_run", "steps_with_conflicting_run_evidence",
                  "steps_without_retained_human_in_run", "steps_in_window_partial_runs", "steps_in_dedup_partial_runs")))
        exact = total["exact"]
        lower = total["positive_lower_bound"]
        equal("步数完整的真人输入均值可复算", exact["mean_observed_steps_per_input"],
              exact["observed_steps"] / exact["human_inputs"] if exact["human_inputs"] else None)
        equal("完整计步与已观测下限可还原全部已归运行步骤", exact["observed_steps"] + lower["observed_steps"],
              total["observed_steps"])
        equal("确认为零步的运行数可复算", total["confirmed_zero"]["runs"],
              sum(r["step_count_status"] == "exact" and r["observed_steps"] == 0 for r in runs["runs"]))
        equal("完整、部分、未知、截断与无法归属的输入覆盖全部真人提交",
              exact["human_inputs"] + lower["human_inputs"] + total["unknown"]["human_inputs"]
              + coverage["inputs_in_window_partial_runs"] + coverage.get("inputs_in_dedup_partial_runs", 0)
              + coverage["inputs_without_proven_run"], m1["total_human_turns"])
    equal("各领域文件写入之和 = 可定位的成功文件写入", sum(v["count"] for v in m3["file_ops_domain_distribution"].values()), m3["file_write_operations"])
    equal("可定位工作区和未定位会话覆盖全部真人会话", sum(m3["workspaces"].values()) + m3["sessions_without_workspace"], all_n)
    equal("交错会话分母使用可排序真人会话", m4["sortable_sessions_count"], sum(any(t.get("timestamp") for t in s["turns"]) for s in sessions))
    equal("并行时长不超过可观测执行时长", m4["parallel_seconds"] <= m4["observed_execution_seconds"]
          if m4["observed_execution_seconds"] is not None and m4["parallel_seconds"] is not None else m4["parallel_seconds"] in (None, 0), True)
    reuse, handoff, closure = (m5[k] for k in ("skill_and_script_reuse", "cross_session_handoff_ratio", "codify_to_reuse_conversion"))
    equal("方法调用三种观测状态覆盖全部会话",
          reuse["sessions"] + reuse["sessions_without_observed_call"] + reuse["unknown_sessions"], all_n)
    equal("有真人指定和实际调用的会话可从两类证据核对",
          reuse["human_requested_and_observed_sessions"] <= min(reuse["human_request_sessions"], reuse["sessions"]), True)
    equal("接续覆盖、未知和强制续跑覆盖全部会话",
          handoff["denominator"] + handoff["unknown_sessions"] + handoff["forced_rate_limit_resumes_excluded"], all_n)
    equal("显式接续占比可从会话数复算", handoff["ratio"], handoff["sessions"]/handoff["denominator"] if handoff["denominator"] else None)
    equal("再次读取、可见后续未读和观察不足覆盖全部独立材料",
          closure["unique_reused_paths"] + closure["no_read_in_visible_followup"] + closure["insufficient_followup"],
          closure["unique_paths"])
    equal("已确认再次使用的材料都有跨会话记录", closure["unique_reused_paths"], len(closure["evidence"]))
    return checks


def markdown(checks, raw, coverage):
    m1, m2, m3, m4, m5 = (raw["M"+str(i)] for i in range(1, 6))
    def pct(x):
        return f"{100*x:.1f}%" if x is not None else "无可用分母"
    def val(x):
        return "无观测" if x is None else f"{x:,}"
    def pair(item):
        return f'{item["sessions"]} / {item["denominator"]}（{pct(item["ratio"])}）'
    lines = ["# else human bench · 本次数据核验", "", "下列核验只比较本次输入、清洗明细和输出之间的关系。所有输入经过同一组规则。", "",
             "| 核验项 | 观测 | 可复算值 | 结果 |", "|---|---:|---:|---|"]
    for c in checks:
        def display(v):
            if isinstance(v, float):
                return f"{v:.6f}".rstrip("0").rstrip(".")
            return str(v) if v is not None else "无观测"
        lines.append(f'| {c["name"]} | {display(c["observed"])} | {display(c["expected"])} | {"通过" if c["passed"] else "未通过"} |')
    counts = m1["session_counts"]
    span = " 至 ".join(m1["active_span"]) or "无记录"
    lines += ["", "## 本次观测", "", f'人类交互覆盖 {span}。活跃 {m1["active_days"]} 天。'
              f'已确认有工具调用的会话有 {m1["tool_use"]["sessions_with_calls"]} 个；'
              f'{m1["tool_use"]["sessions_unknown"]} 个会话无法判断是否有调用。',
              "", "| 客户端 | 全部人类会话 | 原生 token | 已定价部分（美元） |","|---|---:|---:|---:|"]
    for client,c in counts["by_client"].items():
        u = m1["token_usage"]["by_client"][client]
        lines.append(f'| {client} | {c["all_human_sessions_count"]} | {val(u["total_tokens"])} | {val(u["priced_subtotal_usd"])} |')
    token_usage = m1["token_usage"]
    catalog = token_usage["pricing_catalog"]
    retrieval = catalog.get("retrieval", {})
    price_source = retrieval.get("label", "指定的价表")
    observed = token_usage["coverage"]
    totals = token_usage["total"]
    historical = catalog["method"] == "native-api-historical-usd-v1"
    price_method = (f'按调用期间生效的厂商第一方全球标准在线 API 美元价逐笔估算，价表核验日期为 {catalog["as_of"]}。'
                    if historical else f'本次按 {catalog["as_of"]} 的固定美元价表估算。')
    lines += ["", "### 模型 API 公开价等值", "",
              price_method + f'价表来源为{price_source}。'
              "输入、输出、缓存读写和适用的长上下文或分时档位按模型区分。"
              + (f' [公开价目来源]({catalog["source_url"]})' if catalog.get("source_url") else ""), "",
              f'已记录 **{val(totals["total_tokens"])}** 个原生 token。'
              f'其中 **{val(totals["priced_tokens"])}** 个可计价，估算小计 **{val(totals["priced_subtotal_usd"])} 美元**，'
              f'另有 **{val(totals["unpriced_tokens"])}** 个未定价。'
              if totals["priced_subtotal_usd"] is not None else
              f'已记录原生 token 为 {val(totals["total_tokens"])}。当前没有可计算的金额。', "",
              f'{observed["sessions_total"]} 个会话中，{observed["sessions_with_observed_usage"]} 个至少有一条用量记录，'
              f'{observed["sessions_with_usage_on_every_turn"]} 个每轮都有记录，{observed["sessions_without_observed_usage"]} 个完全缺少用量。', "",
              "| 模型或日志标识 | 来源 | 原生 token | 未定价 token | 已定价部分（美元） |", "|---|---|---:|---:|---:|"]
    for row in token_usage["by_model"]:
        # Model identifiers are supplied by logs, so keep arbitrary names inside a table cell.
        label = str(row["label"]).replace("|", "&#124;").replace("\n", " ")
        amount = "—" if row["priced_subtotal_usd"] is None else f'{row["priced_subtotal_usd"]:,.2f}'
        clients = "、".join(sorted(row["by_client"])).replace("|", "&#124;").replace("\n", " ")
        lines.append(f'| {label} | {clients} | {row["native_tokens"]:,} | {row["unpriced_tokens"]:,} | {amount} |')
    from metrics.usage import UNPRICED_REASON_LABELS
    if totals["unpriced_tokens"]:
        lines += ["", "| 未定价原因 | 原生 token |", "|---|---:|"]
        for reason, n in sorted(totals["unpriced_reasons"].items(), key=lambda pair: -pair[1]):
            key, _, category = reason.partition(":")
            explanation = UNPRICED_REASON_LABELS.get(key, key) + (f"（{category}）" if category else "")
            lines.append(f"| {explanation} | {n:,} |")
    lines += ["", "各模型按原生分词器计量。总额按未舍入的各项金额加总后取到美分。"
              "金额表示公开 API 价等值；个人实付还取决于订阅、渠道、折扣和其他费用。"
              "单价、原生计数、未定价原因与价表指纹见 raw_telemetry.json。"]
    lines += ["", "| 人类轮数 | 会话数 | 占比 |","|---|---:|---:|"]
    for k, label in zip(("turn_1","turn_2_5","turn_6_20","turn_21_plus"), ("1 轮","2–5 轮","6–20 轮","21 轮及以上")):
        d = m1["session_depth_distribution"][k]
        lines.append(f'| {label} | {d["count"]} | {pct(d["ratio"])} |')
    if "native_runs" in m2:
        runs = m2["native_runs"]
        lines += ["", "## 真人输入与运行", "", "均值和中位数使用步数完整的运行，包含确认零步。其他运行按证据单列。",
                  "", "| 来源 | 完整运行 | 完整运行中的输入 | 完整步数 | 平均步数/条输入 | 步数中位数 | 最多步数 | 确认零步运行 | 仅有下限的运行 | 无执行记录且步数未知的运行 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, row in [*runs["by_client"].items(), ("合计",runs["total"])]:
            exact = row["exact"]
            avg = exact["mean_observed_steps_per_input"]
            lines.append(f'| {name} | {exact["runs"]} | {exact["human_inputs"]} | {exact["observed_steps"]} | '
                         f'{val(round(avg, 2) if avg is not None else None)} | {val(exact["median_observed_steps_per_run"])} | '
                         f'{val(exact["max_observed_steps_per_run"])} | {row["confirmed_zero"]["runs"]} | '
                         f'{row["positive_lower_bound"]["runs"]} | {row["unknown"]["runs"]} |')
    a, r, h, c = (m5[x] for x in ("asset_maintenance_count","skill_and_script_reuse","cross_session_handoff_ratio","codify_to_reuse_conversion"))
    lines += ["", "## 执行、工作范围与并行", "",
              "| 观测 | 数量 |","|---|---:|",
              f'| 单轮执行步数，中位数 / P90 / 最大值 | {val(m2["step_count"]["median"])} / {val(m2["step_count"]["p90"])} / {val(m2["step_count"]["max"])}（{m2["step_count"]["n"]} 轮） |',
              f'| 使用过 / 反复使用的工作区 | {m3["workspaces_count"]} / {m3["repeated_workspaces_count"]} |',
              f'| 交错会话 / 可排序会话 | {m4["interleaved_session_count"]} / {m4["sortable_sessions_count"]} |',
              f'| 并行 / 可观测执行时长（秒） | {val(m4["parallel_seconds"])} / {val(m4["observed_execution_seconds"])} |',
              f'| 同时执行的会话峰值 | {val(m4["peak_concurrent_agents"])} |',
              "", "## 沉淀与复用", "", "| 观测到的行为 | 本次结果 |","|---|---:|",
              f'| 维护规范、记忆、模板等资产 | {a["file_write_operations"]} 次写入，涉及 {a["sessions"]} 个会话 |',
              f'| 有实际方法调用的会话 | {r["sessions"]} |',
              f'| 同轮真人明确指定且实际调用的会话 | {r["human_requested_and_observed_sessions"]} |',
              f'| 真人显式接续前序工作的会话 | {pair(h)} |',
              f'| 后续会话再次读取或调用的独立材料 | {c["unique_reused_paths"]} |',
              f'| 可见后续中未观察到再次使用的材料 | {c["no_read_in_visible_followup"]} |',
              f'| 后续观察不足的材料 | {c["insufficient_followup"]} |',
              "", "完整分母、可判数和事件证据见 raw_telemetry.json。"]
    measurement = coverage.get("measurement")
    if measurement:
        unknown = sum(measurement["undated_transcripts_by_client"].values())
        unverified = sum(measurement["unverified_owner_transcripts_by_client"].values())
        lines.extend(["", "## 来源和可观测范围", "",
                      f'有 {unverified} 条本地副本无法确认由本机用户发起，保存在 unattributed_sessions.jsonl，单独列示。',
                      f'另保留 {unknown} 条缺少人类发言时间的记录，合计 {measurement["undated_human_turns"]} 轮。它们存放在 unplaced_sessions.jsonl，无法确定其时间窗口归属。',
                      f'窗口内有 {measurement["sessions_without_visible_tools"]} 个会话无法完整观测工具历史，{measurement["sessions_without_visible_text"]} 个会话可确认发言角色和时间但正文不可读。实质会话和步骤数仅统计可证实的行为。',
                      "原生数据库、会话日志、归档和导出共用同一条清洗管道。coverage_report.json 列出数据源、去重前观测和未识别候选文件。"])
    return "\n".join(lines) + "\n"


def source_report(coverage, native_runs=None):
    scope = coverage["measurement"]
    dated = scope["dated_sessions_in_window_by_client"]
    outside = scope["dated_sessions_outside_window_by_client"]
    undated = scope["undated_transcripts_by_client"]
    private = scope["unverified_owner_transcripts_by_client"]
    lines = ["# else human bench · 本机记录覆盖", "",
             "按数据实际保存的位置和格式查找会话。下表基于每条记录可确认的时间与归属；同一会话的多个本地副本先去重。", "",
             "| 来源 | 窗口内人类会话 | 全部发言在窗口外 | 缺少时间 | 归属待确认 |", "|---|---:|---:|---:|---:|"]
    for client in sorted(dated.keys() | outside.keys() | undated.keys() | private.keys()):
        lines.append(f"| {client} | {dated.get(client,0)} | {outside.get(client,0)} | {undated.get(client,0)} | {private.get(client,0)} |")
    if native_runs:
        lines += ["", "## 各来源的运行计步证据", "",
                  "| 来源 | 真人输入 | 可辨运行 | 完整计步 | 仅有步数下限 | 无执行记录且步数未知 | 截断运行 | 已归运行的执行步 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for client, counts in sorted(native_runs["coverage"]["by_client"].items()):
            row = native_runs["by_client"][client]
            clipped = counts["window_partial_runs"] + counts.get("dedup_partial_runs", 0)
            lines.append(f'| {client} | {counts["human_inputs"]} | {counts["human_runs"]} | '
                         f'{row["exact"]["runs"]} | {row["positive_lower_bound"]["runs"]} | {row["unknown"]["runs"]} | '
                         f'{clipped} | {row["observed_steps"]} |')
    lines.extend(["", "## 可观测边界", "",
                  f"- 有 {scope['sessions_without_visible_text']} 个窗口内会话只有发言角色、时间等元数据，正文不可读。",
                  f"- 有 {scope['sessions_without_visible_tools']} 个窗口内会话的工具历史不可完整观测。已确认的实质会话、工具步数和用量按各自可见证据汇总。"])
    codex_sources = scope.get("codex_retained_source_formats", {})
    if codex_sources:
        counts = [f"{n} 场{label}" for k,label in CODEX_SOURCE_LABELS.items() if (n := codex_sources.get(k,0))]
        unknown = sum(n for k,n in codex_sources.items() if k not in CODEX_SOURCE_LABELS)
        if unknown:
            counts.append(f"{unknown} 场缺少存储来源标记")
        lines.append("- 窗口内保留的 Codex 会话中，" + "，".join(counts) + "。")
    errors = Counter()
    for formats in coverage.get("codex",{}).get("rollout_read_errors",{}).values():
        for reasons in formats.values():
            errors.update(reasons)
    if errors:
        names = {"decoder_unavailable":"缺少 zstd 解码器", "permission_denied":"读取权限受限",
                 "invalid_compressed_data":"压缩数据无效", "decoder_process_failed":"解码进程未成功完成",
                 "file_not_found":"未找到源文件", "invalid_json":"JSON 格式无效", "io_error":"其他读取错误"}
        details = [f"{names.get(k,k)} {n} 次" for k,n in sorted(errors.items())]
        lines.append("- Codex 原始日志读取告警按尝试次数统计，" + "、".join(details) +
                     "。同一文件的文件头和正文可分别产生告警。")
    gemini = coverage.get("gemini",{}).get("desktop_index_only_sessions",0)
    if gemini:
        lines.append(f"- Gemini 桌面端另有 {gemini} 条会话索引，未找到对应的人类发言。")
    code = coverage.get("claude_cowork",{}).get("code_index_no_visible_body",0)
    if code:
        lines.append(f"- Claude 桌面端的 Code 索引中，有 {code} 条没有找到本机对应的正文。")
    gpt = coverage.get("claude_chat",{}).get("chatgpt_index_ids_without_cached_body",0)
    if gpt:
        lines.append(f"- ChatGPT 的本地索引中另有 {gpt} 个会话 ID，缓存未提供对应的消息正文。")
    for value in coverage.get("desktop_sources",{}).get("other_local_stores",{}).values():
        if isinstance(value,dict) and value.get("status") == "encrypted_or_unknown_database":
            lines.append(f"- {value['client']} 的本地数据库为密文或未识别格式。")
    scan = coverage["discovery"]
    lines.extend(["", "## 发现记录", "",
                  f"原生解析之外，检查了 {scan['files_probed']} 个候选文件。{scan['unresolved_candidates']} 个候选路径未识别出可归属的会话，可能是索引、应用状态或同名普通文件。这个数字不能折算成遗漏的会话数。",
                  "", "coverage_report.json 列出搜索位置、已知格式的处理结果、未识别路径、读取失败原因及通用发现跳过的目录。已识别但缺少时间的对话在 unplaced_sessions.jsonl，归属待确认的对话在 unattributed_sessions.jsonl。"])
    return "\n".join(lines)+"\n"
