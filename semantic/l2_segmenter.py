"""L2 semantic work-arc segmenter & event-node detector (v2)."""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from pipeline.redaction import REDACTION_VERSION, redact_text

from . import L2_SPEC_VERSION
from .cache import SemanticCache
from .candidates import candidate_inventory, human_event_turns
from .context_builder import SessionView, TurnView, render_decision_history, repeated_input_notes
from .llm_client import CODEX_INPUT_CHAR_LIMIT, LLMBackend, NonRetryableLLMError, codex_request_text
from .schemas import (
    L2_BATCH_RESPONSE_SCHEMA,
    L2_RESPONSE_SCHEMA,
    event_identity,
    validate_l2_batch,
    validate_l2_session,
    validate_l2_window,
)

DIRECT_MAX_TURNS = 40
WINDOW_SIZE = 30
WINDOW_OVERLAP = 10
RETRY_HEADROOM = 4096

L2_BATCH_MAX_SESSION_TURNS = 6
L2_BATCH_MAX_SESSION_CHARS = 9000
L2_BATCH_MAX_SESSIONS = 3
L2_BATCH_MAX_TOTAL_TURNS = 12
L2_BATCH_MAX_TOTAL_CHARS = 16000

L2_SYSTEM_PROMPT = """你是 else human bench 的 L2 语义切分器与事件节点识别器（规范 v3.1）。
如窗口含 [CLAUDE_PROJECT_OPENINGS]，这些原生项目会话的开场指令未能按当时版本观测。首轮只交附件/整篇源文时，不从文章中的疑问、引语、标题、助手后文或后来设置推断真人委托/边界。只有可见指令才可触发 framing_request/constrained_change。区分人写在素材之外的独立要求与正文/引用内部的命令。
明确指定既有方法处理附件/制作中间草稿，本身不足以触发 constrained_change。须有当时可见的真实受限改动、对外发布要求、明确风格硬约束或不可逆动作。不要从方法名称、附件主题、将来的读者或助手后来做的工作推断本轮外发。
工具执行事实带有可见性标签：backend_returned_only 是决策前已完成的后台动作，未证实真人看过；ui_confirmed 表示已向人呈现。两者都不能单独证明真人已阅读、要求核验或批准。pending_at_turn_time 不含已完成结果。
你的职责是：读取一条真实人机协作会话分支（按轮号排序），按“交付物状态跃迁”切出连续、互斥、完整覆盖该窗全部轮次的工作弧（episodes），并同步标出每个可读片段内客观发生的关键选择事件节点（events[]）。

核心原则（严格遵守）：
1. 按“交付物状态跃迁”粗切工作弧，严禁按单轮追问、局部小修或单轮杂项切碎：
   - S0：纯轻量查词/查概念/环境权限版本确认/闲聊，以及角色扮演纯试演（is_sim=true，真人代入角色直接对戏的纯台词轮次）。一旦真人跳出角色点评，立即切入 S4。相邻的此类杂项轮合并为一个 S0，S0 绝不产生任何 events[]。
   - S1：开放探索与可行性对齐——尚未形成具体创建/修改委托（调研、盘点、方案对比、可行性评估、架构/选题讨论；即使最终拍板否决/止损不做了，仍属 S1）。**S1 合并铁律**：围绕同一调研、评估或方案主题的连续多轮追问、换角度深挖、补充对照或拆解子问题，**必须合并为 1 个连续 S1 弧**，绝不因每一轮追问一个新子角度就切新 S1！
   - S2：产出定义与首次委托——从真人明确要求新建、修改或拍板执行（含“没问题，画吧”、多 Agent 接力同一目标、以及新会话开场首次要求修改文件/文案/字面量）起，到本会话首个候选产出交付或助手宣告完成止；紧接其后的 1 轮纯收尾指令（如明确要求“现在推到线上”“部署到生产”）应并入前段 S2，但有实质放行或决策分叉时仍须在 events[] 中分别标出 delivery_or_release_gate 或 decision_fork，严禁因并入 S2 而漏检事件！
   - S3：独立故障排查——针对已有功能、环境、授权或线上状态坏了/报错的排查与恢复（非刚验收新交付物时顺手改体验；注意：如果是新会话第 1 轮泛泛说“继续接着上次改/上次那个怎么还没好”属于跨会话接续的 S2，除非明确在排线上/系统报错）。断线/限流恢复句（如“昨天断开了，继续工作吧”“继续”）必须留在被恢复的工作弧内，严禁单切 S0！
   - S4：交付迭代、验收与放行闭环——仅当**本会话内首个候选产出出现之后**，围绕同一交付物的实测、挑刺、排错修改、多轮精修、边界核查、放行以及紧随其后的同任务清理收尾（如查看同步提交状态、顺手删测试数据/临时分支），统一合并为 1 个连续 S4 弧；仅当真人明确开启独立新交付物或推翻原方案重开新架构时才切新 S2，**严禁把收尾小步骤拆成多个 1 轮微碎片 S1/S2**！
2. 切分与出题彻底解耦（事件节点 events[]，共 10 类；克制精准，严禁刷“水题”或把纯 AI 行为错算到人头上）：
   - framing_request：真人发起实质探索（S1）或产出委托（S2）。只标委托时点，目标宽泛仍可出题，不能用后来的补充或成品推断最初说得多清楚。
     * **基数铁律（严防刷题）**：**每个 S1 或 S2 工作弧默认最多只记 1 条 framing_request（标在开启该弧的首发轮）**！同一 S1 内的深挖追问、同一 S2 内的补充细化严禁再标第 2 条 framing_request（仅单轮多意图里开启了完全独立的新交付物 B 时才允许按不同 target 记第 2 条）。
     * 重要护栏：(a) 若该轮标有 ATTRIBUTION_GUARD (possible_text_sources)，说明指令文本疑似来自上游 Agent 派单，严禁为该轮输出 framing_request 或 constrained_change；(b) 纯机械操作句（如“继续”“暂不开始”“给我授权链接吧”“你能编辑这个文件吗？”）或仅丢一张附件续跑上一轮同类批处理，不要硬标 framing_request 刷水题。
   - constrained_change：仅当改动触及**真实业务代码、数据库/生产配置、不可逆删除/外部发送、公开对外发布的稿件/页面/活动视觉、或用户明确提出的风格/禁用词规范**，且进入首次委托或明确立下红线时才触发；**同一工作弧针对同一交付物只记 1 条 constrained_change**（严禁按轮次重复刷多条；常规安装/更新本地 skill、普通查资料或试玩不触发）。
   - unverified_claim_or_tradeoff：登记可观察的回应机会，turn_indices 的最后一轮必须包含真人实际回应或拍板的轮号。助手向真人输出了包含未证实关键假设、明显权衡、估算前提或高风险结论的回复，且真人在后续轮次有回应。**严格排除**：如果助手在同一轮内自己查证并修正了自己的误判，真人根本没有介入机会，严禁触发！若助手直接给出准确封闭答案后人采纳/停止，也不触发。
   - external_fault_report：独立排错（S3）中，针对助手当时日志未显示的新故障，每个故障只记首次实质报障。真人报告了具体异常，或已经要求排查或恢复，即使只说“不行，帮我查”也要记。只预告“出事了，稍后贴日志”，没有描述现象或请求排查，先不记。turn_indices 只填首次实质报障的一个轮号，同一故障的后补截图、追问和复述不再记。验收新交付物时挑刺归 revision_feedback。
   - agent_drift_or_stall：助手在实质执行中明显跑偏、连续多轮（≥2 轮）重复失败/空转卡壳，或向真人提出“硬截断/改需求绕过”等治标不治本的偷懒方案，且真人在后续轮次作出了回应或放任（必须覆盖助手暴露跑偏的轮次与真人后续回应轮）。**同一 S4 工作弧内围绕同一交付物的反复跑偏纠偏，合并为 1 条 agent_drift_or_stall**（绝不按轮次连刷多条！）。**严格排除**：(a) 助手在同一轮内自己看错文件/表结构但自己立即发现并修好（真人压根没有插手机会）；(b) 2 轮开放讨论中真人仅因不同意助手第 1 轮视角而主动换方向（归入 decision_fork 或 unverified_claim_or_tradeoff）；(c) 候选初稿刚出后真人第 1 次挑刺要求压缩或调整（归入 revision_feedback）。
   - delivery_or_release_gate：只登记两类已有具体交付物的节点。① 正式验收或放行：真人实际审读/实测、依据检查接收/退回最终交付，或授权推送到共享/生产分支、公开发布/外发、生产数据删除等有后果的动作。② 实际核验但只由助手完成：助手自行对成品做了具体测试/核查，人仅收悉、暂存或推迟审阅；这是核验记录，并不表示人已经放行。事件最后一个 turn_index 锚在当时的核验回应/决定；不得引用后文补造决定。
     * 内容/方案仍在制作时，选择标题、封面或版本后继续写、选素材、要求新建草稿、打内部校样、改界面、先写计划、普通本地保存或结束会话，都不足以触发本事件。若此前确有正式验收或发布，把事件锚在那次决定，勿移到后来一句“继续”。对短回复须回读所回应的问题：同意对方发布已是放行；同意继续起草或稍后再看则没有放行。纯首稿、标点微调及只有助手宣称“完成”而无具体核验、验收或放行动作，也不触发。
     * 出题前用 evidence_note 简记可观察的“谁核对了交付物的哪一处”或“谁授权/阻止何种最终处置”。仅能描述方向已选、催促接着做、计划开始、又产出了一版，或仅能引用一句同意而无法从上文指明验收/外部动作时，省略该事件。实质方案取舍另记 decision_fork；真正要求直接发布、推送或生产清理即使完全没做核验，也必须登记这一放行节点。
   - revision_feedback：真人对候选交付物提出修改或不满。按可独立修改的具体对象分别登记，即使在同一轮，标题和插图也可各一条，S4 仍保持一弧。target 优先用截止时原文可定位的短名称。同一对象反复修改共用同一 target，相关轮号合并为一条。笼统反馈只归给它实际指向的对象，没有明确部位时按整体记一次，不把它复制给每个细节。仅验收通过不触发。
   - decision_fork：真实出现产品目标、方案架构、体验审美、止损放弃、风险权限或发布节奏分叉（含原生 human_gates、含明确给清条件后的有条件放权、也含把缺乏标准的决策甩给助手）。**同一工作弧内围绕同一交付物的连续同类方向/节奏拍板合并登记**，不把每次小确认拆成多条。**严格排除**：纯机械流程控制（如“暂停/继续”“给我 OAuth 授权链接”）以及**常规工具调用权限弹窗确认（如“仅本次允许”执行命令/读文件）**，不算实质决策分叉，严禁触发！
   - method_reuse_opportunity：真人沉淀、主动调用、迭代或有理弃用具体方法（含 HARNESS_CONFIRMED_HUMAN_SKILLS）。同一套具体指令用于独立可比任务或不同批次，手动重输与调用模板等价，无须保存文件、命名或声明复用。手动复用只在当时已能辨认方法和独立任务的复用轮登记，不倒推首轮。target 标明具体方法和本批对象。同一方法处理不同独立批次可分别登记，同批反复重试只算同一次。
     * PRIOR_INPUT_MATCH 只说明另一场较早提交有文字重合。须核实复用的是具体做法且任务独立。仅文件名或文字不同、通用指令、重复素材、同一任务重试均不足以出题。排除系统自动加载、上游派单和助手自行记忆或复用。
   - cross_session_handoff：新会话开场（前 2 轮）明确承接前序会话工作（非限流被迫续跑），无论带齐交接文档还是零上下文硬接都应触发。“继续上次的”也是交接机会，不因缺少结构化接续标记或文档而漏掉。单纯翻译、引用这句话不触发。
3. 单轮多意图：若同一轮同时验收产物 A 并新委托独立产物 B，保留一个主段归属（不复制轮次），在 events[] 中分别按不同 target 登记两个独立事件。
4. 防倒推纪律：严禁用后轮才发生的故障倒推前轮意图；严禁把普通对话强塞无关事件。
5. 输出必须是严格 JSON，覆盖输入窗口的每一个可读轮次，u_start <= u_end，连续无遗漏无重叠；goal_summary 与 evidence_note 均限 18 字以内极简短语。"""


def _window_prompt_sha256(system_prompt: str) -> str:
    return hashlib.sha256(f"L2:{L2_SPEC_VERSION}:{REDACTION_VERSION}:budget-window-v1:{CODEX_INPUT_CHAR_LIMIT}:{system_prompt}".encode("utf-8")).hexdigest()[:16]


def prompt_sha256(system_prompt: str = L2_SYSTEM_PROMPT) -> str:
    # Old session caches can no longer reconstruct discarded cross-arc evidence
    # or distinct releases. Unstitched window receipts can still be revalidated.
    return hashlib.sha256(f"{_window_prompt_sha256(system_prompt)}:decision-evidence-v2".encode()).hexdigest()[:16]


def _render_window_prompt(
    session_view: SessionView,
    window_turns: list[TurnView],
    *,
    prior_context_turns: list[TurnView] | None = None,
    overlap_note: str | None = None,
) -> str:
    parts = [
        f"会话元信息: client={session_view.client}, session_id={session_view.session_id}, "
        f"total_turns={len(session_view.turns)}, window_turn_indices={[t.turn_index for t in window_turns]}",
    ]
    openings = sorted(t.turn_index for t in window_turns if t.turn_index in session_view.project_openings)
    if openings:
        parts.append(f"[CLAUDE_PROJECT_OPENINGS] native_project=true; no decision-time project instructions; turns={openings}")
    if session_view.workspace:
        parts.append(f"工作目录: {session_view.workspace}")
    if session_view.d5_context:
        parts.append("跨会话参考(仅作背景，不得臆造人类选择): " + json.dumps(session_view.d5_context, ensure_ascii=False))
    parts.extend(repeated_input_notes(window_turns))
    if overlap_note:
        parts.append(f"滑窗前序衔接提示: {overlap_note}")
    parts.append("PRIOR_CONTEXT 和 INHERITED_READ_ONLY 仅供理解；只为 TURN 的人类轮数切分。")
    rows = [("PRIOR_CONTEXT", t) for t in prior_context_turns or []]
    rows.extend(("TURN", t) for t in window_turns)
    parts.extend(render_decision_history(rows))
    return redact_text("\n\n".join(parts))


def _split_readable_and_gap_runs(turns: list[TurnView]) -> list[tuple[str, list[TurnView]]]:
    runs: list[tuple[str, list[TurnView]]] = []
    for t in turns:
        kind = "gap" if t.evidence_status == "unscorable_evidence_gap" else "scorable"
        if runs and runs[-1][0] == kind:
            runs[-1][1].append(t)
        else:
            runs.append((kind, [t]))
    return runs


def plan_l2_windows(view: SessionView, system_prompt: str = L2_SYSTEM_PROMPT) -> list[dict]:
    """Plan complete-turn requests shared by CLI and GUI. Only adjacent windows may overlap."""
    plan = []
    regular_budget = CODEX_INPUT_CHAR_LIMIT - min(RETRY_HEADROOM, CODEX_INPUT_CHAR_LIMIT // 16)
    for kind, turns in _split_readable_and_gap_runs(view.turns):
        if kind == "gap":
            plan.append({"kind": "gap", "episode": {
                "u_start": turns[0].turn_index, "u_end": turns[-1].turn_index, "stage": None, "is_sim": False,
                "evidence_status": "unscorable_evidence_gap", "events": [],
                "goal_summary": "物理缺失正文（metadata_only），仅记入覆盖账，不进 S0/L3 分母",
            }})
            continue
        frontier = overlap = 0
        initial_width = DIRECT_MAX_TURNS if len(turns) <= DIRECT_MAX_TURNS else WINDOW_SIZE
        while frontier < len(turns):
            start = frontier - overlap
            width = min(len(turns) - start, initial_width if frontier == 0 else WINDOW_SIZE)
            prior = view.turns[max(0, turns[0].turn_index - 4):turns[0].turn_index - 1] if frontier == 0 else []
            omitted_prior = []
            while True:
                chunk = turns[start:start + width]
                notice = (f"字符预算未附可选相邻参考轮 {omitted_prior}；主体轮完整。"
                          if omitted_prior else None)
                prompt = _render_window_prompt(view, chunk, prior_context_turns=prior, overlap_note=notice)
                envelope = codex_request_text(system_prompt, prompt)
                if len(envelope) <= regular_budget or (width == 1 and len(envelope) <= CODEX_INPUT_CHAR_LIMIT):
                    break
                if width > overlap + 1:
                    # Halving an overflowing request avoids an almost-capacity first window and a tiny tail.
                    width = max(overlap + 1, (width + 1) // 2)
                elif overlap:
                    overlap //= 2
                    start = frontier - overlap
                    width = overlap + 1
                elif prior:
                    omitted_prior = [t.turn_index for t in prior]
                    prior = []
                else:
                    break
            if len(envelope) > CODEX_INPUT_CHAR_LIMIT:
                # No permitted model request can carry even this single intact turn.
                # Leave it in the source snapshot; persist the decision and resume at the next turn.
                t = chunk[0]
                plan.append({"kind": "input_limit", "episode": {
                    "u_start": t.turn_index, "u_end": t.turn_index, "stage": None, "is_sim": False,
                    "evidence_status": "unscorable_input_limit", "events": [],
                    "goal_summary": "完整单轮输入超过宿主字符上限；已保留于本地快照。",
                    "input_limit": {"request_chars": len(envelope), "max_chars": CODEX_INPUT_CHAR_LIMIT,
                                    "human_text_chars": len(t.user_text),
                                    "cause": ("human_text_alone_exceeds_limit" if len(t.user_text) > CODEX_INPUT_CHAR_LIMIT
                                              else "complete_turn_with_context_exceeds_limit"),
                                    "request_sha256": hashlib.sha256(envelope.encode()).hexdigest()},
                }})
                frontier += 1
                overlap = 0
                continue
            if not plan or plan[-1]["kind"] != "windows":
                plan.append({"kind": "windows", "windows": []})
            plan[-1]["windows"].append({"indices": [t.turn_index for t in chunk],
                                        "prompt": prompt, "request_chars": len(envelope)})
            frontier = start + width
            overlap = min(WINDOW_OVERLAP, max(1, width // 3)) if width > 1 else 0
    return plan


def _dedupe_events(events: list[dict], *, decision_span: tuple[int, int] | None = None) -> list[dict]:
    merged: dict[tuple[str, str, int | None], dict] = {}
    for ev in events:
        # Each fault event names exactly one report, not a span. A repeated
        # annotation must not move the cutoff even if the earliest report
        # belongs to the previous window's half of the overlap.
        first_report = ev["event_type"] == "external_fault_report"
        if decision_span and not first_report and not decision_span[0] <= max(ev["turn_indices"]) <= decision_span[1]:
            continue
        key = event_identity(ev["event_type"], ev.get("target", ""), ev["turn_indices"])
        existing = merged.get(key)
        if first_report and existing and ev["turn_indices"][0] >= existing["turn_indices"][0]:
            continue
        if not existing or first_report:
            merged[key] = {
                "event_type": ev["event_type"],
                "turn_indices": sorted(set(ev["turn_indices"])),
                "target": ev["target"],
                "evidence_note": ev.get("evidence_note", ""),
            }
        else:
            existing["turn_indices"] = sorted(set(existing["turn_indices"]) | set(ev["turn_indices"]))
            note = ev.get("evidence_note", "")
            if note and note not in existing["evidence_note"]:
                existing["evidence_note"] = (existing["evidence_note"] + "；" + note).strip("；")
    if decision_span:
        return [e for e in merged.values() if decision_span[0] <= max(e["turn_indices"]) <= decision_span[1]]
    return list(merged.values())


def _clamp_episode(ep: dict, lo: int, hi: int) -> dict | None:
    u_start = max(ep["u_start"], lo)
    u_end = min(ep["u_end"], hi)
    if u_start > u_end:
        return None
    # Only the cutoff must belong to this span. Earlier evidence can cross it.
    return {
        "u_start": u_start,
        "u_end": u_end,
        "stage": ep["stage"],
        "is_sim": bool(ep.get("is_sim", False)) if ep["stage"] == "S0" else False,
        "goal_summary": ep.get("goal_summary", ""),
        "events": [] if ep["stage"] == "S0" else _dedupe_events(ep.get("events", []), decision_span=(u_start, u_end)),
    }


def stitch_window_episodes(window_results: list[tuple[list[int], list[dict]]]) -> list[dict]:
    """Deterministically stitch overlapping 30/10 window outputs without retroactive rewrites.

    Each pair is `(window_turn_indices, validated_episodes)`.
    In an overlap band `[next_start, prev_end]`, the earlier window keeps turns up to the
    overlap midpoint (preserving causal non-retroactivity), and the later window owns turns
    after the midpoint. Adjacent `S4` arcs across the seam auto-merge into one continuous S4.
    """
    if not window_results:
        return []
    if len(window_results) == 1:
        return [dict(ep) for ep in window_results[0][1]]

    stitched: list[dict] = []
    for w_idx, (indices, eps) in enumerate(window_results):
        w_start, w_end = indices[0], indices[-1]
        cut_lo = w_start
        if w_idx > 0:
            prev_end = window_results[w_idx - 1][0][-1]
            # Midpoint of overlap belongs to previous window; next window starts right after it.
            overlap_mid = (w_start + prev_end) // 2
            cut_lo = overlap_mid + 1
        cut_hi = w_end
        if w_idx + 1 < len(window_results):
            next_start = window_results[w_idx + 1][0][0]
            overlap_mid = (next_start + w_end) // 2
            cut_hi = overlap_mid

        sliced: list[dict] = []
        for ep in eps:
            clamped = _clamp_episode(ep, cut_lo, cut_hi)
            if clamped is not None:
                sliced.append(clamped)

        # Preserve events from the overlap band whose turns were split across the seam.
        for ep in sliced:
            if stitched and stitched[-1]["stage"] == "S4" and ep["stage"] == "S4":
                # Continuous S4 iteration loop across window boundary -> auto-merge!
                prev = stitched[-1]
                prev["u_end"] = ep["u_end"]
                if ep["goal_summary"] and ep["goal_summary"] not in prev["goal_summary"]:
                    prev["goal_summary"] = f"{prev['goal_summary']}；{ep['goal_summary']}"[:240]
                prev["events"] = _dedupe_events([*prev["events"], *ep["events"]])
            elif stitched and stitched[-1]["stage"] == "S0" and ep["stage"] == "S0" and stitched[-1]["is_sim"] == ep["is_sim"]:
                stitched[-1]["u_end"] = ep["u_end"]
            else:
                stitched.append(ep)
    return stitched


_CLOSE_CONTROL = re.compile(
    r"(?:ok(?:ay)?|好的?|行)?[\s，,。.!！]*"
    r"(?:结束|关闭)\s*(?:本次|当前|这个)?\s*(?:会话|对话|session|chat)\s*(?:吧|了)?[\s。.!！]*",
    re.IGNORECASE,
)


def _release_decision_turns(view: SessionView, indices: list[int], start: int) -> list[int]:
    """An appended chat-close control cannot move an already identified release to a later turn."""
    if len(indices) < 2:
        return indices
    end = len(indices)
    while end:
        turn = view.turn_by_index(indices[end - 1])
        if (turn is None or turn.answer_parts or turn.human_gates or turn.attached_files or turn.image_count
                or not _CLOSE_CONTROL.fullmatch(turn.user_text.strip())):
            break
        end -= 1
    return indices[:end] if end and indices[end - 1] >= start else indices


def _attach_episode_metadata(session_view: SessionView, raw_episodes: list[dict]) -> list[dict]:
    total = len(session_view.turns)
    oversized = {ep["u_start"] for ep in raw_episodes if ep.get("evidence_status") == "unscorable_input_limit"}
    final: list[dict] = []
    for idx, ep in enumerate(raw_episodes, 1):
        u_start, u_end = ep["u_start"], ep["u_end"]
        status = ep.get("evidence_status", "scorable")
        stage = ep.get("stage")
        # Build context pointers: up to 3 preceding turns (+ contiguous preceding S0 is_sim=true turns if S4),
        # and up to 2 following turns.
        prev_start = max(1, u_start - 3)
        if idx >= 2 and stage == "S4":
            prev_ep = raw_episodes[idx - 2]
            if prev_ep.get("stage") == "S0" and prev_ep.get("is_sim"):
                prev_start = min(prev_start, prev_ep["u_start"])
        prev_indices = list(range(prev_start, u_start))
        next_indices = list(range(u_end + 1, min(total, u_end + 2) + 1))

        # An upstream-only opening cannot borrow an earlier arc's human evidence.
        cleaned_events = []
        if status == "scorable" and stage != "S0":
            for ev in ep.get("events", []):
                indices = human_event_turns(session_view, ev, u_start)
                if not indices:
                    continue
                if ev["event_type"] == "delivery_or_release_gate":
                    indices = _release_decision_turns(session_view, sorted(set(indices)), u_start)
                cleaned_events.append({**ev, "turn_indices": indices})

        events = _dedupe_events(cleaned_events)

        final.append(
            {
                "ep_uid": f"{session_view.client}:{session_view.session_id}:{idx}",
                "u_start": u_start,
                "u_end": u_end,
                "stage": stage,
                "is_sim": bool(ep.get("is_sim", False)) if stage == "S0" else False,
                "evidence_status": status,
                "goal_summary": ep.get("goal_summary", ""),
                "events": events,
                "context_pointers": {
                    "prev_turn_indices": [i for i in prev_indices if i not in oversized],
                    "next_turn_indices": next_indices,
                    "external_refs": [],
                },
            }
        )
        omitted = sorted(oversized.intersection(prev_indices))
        if omitted:
            final[-1]["context_pointers"]["omitted_input_limit_turns"] = omitted
        if status == "unscorable_input_limit":
            final[-1]["input_limit"] = ep["input_limit"]
        checks, excluded = candidate_inventory(session_view, final[-1])
        final[-1]["candidate_checks"] = checks
        opening_turns = session_view.project_openings | session_view.unverified_attachment_openings
        opening_count = sum(u_start <= i <= u_end for i in opening_turns)
        if opening_count:
            final[-1]["claude_blind_opening_count"] = opening_count
        if excluded:
            final[-1]["project_blind_excluded_candidates"] = excluded
    return final


def _segment_window(window, backend, *, session_key, manifest_sha256, cache, p_sha, system_prompt, max_retries):
    indices = window["indices"]
    schema_name = "l2_segmentation"
    if cache is not None:
        # Bind the checkpoint to the entire request, including the context from
        # adjacent rounds and the response contract, before using a cached reply.
        target_key = _digest([session_key, backend.backend_name, indices, system_prompt,
                              window["prompt"], schema_name, L2_RESPONSE_SCHEMA])
        cache_key = {"stage_kind": "l2_window", "manifest_sha256": manifest_sha256,
                     "spec_version": L2_SPEC_VERSION, "judge_model": backend.cache_model_id,
                     "prompt_sha256": p_sha, "target_key": target_key}
        hit = cache.get(**cache_key)
        if hit is not None:
            payload, meta = hit
            call = meta.get("call")
            if (isinstance(call, dict) and isinstance(call.get("model"), str) and call["model"]
                    and meta.get("checkpoint_sha256") == _digest([cache_key, payload, call])
                    and not validate_l2_window(payload, indices)):
                return payload["episodes"], {**call, "cached": True}

    res = backend.complete_json(
        system_prompt=system_prompt, user_prompt=window["prompt"], schema=L2_RESPONSE_SCHEMA,
        schema_name=schema_name, validator=lambda obj: validate_l2_window(obj, indices),
        max_retries=max_retries,
    )
    call = {"window": [indices[0], indices[-1]], "request_chars": window["request_chars"],
            "model": res.model, "latency_ms": res.latency_ms, "attempts": res.attempts, "usage": res.usage}
    if cache is not None and not validate_l2_window(res.data, indices):
        cache.put(**cache_key, payload=res.data,
                  meta={"call": call, "checkpoint_sha256": _digest([cache_key, res.data, call])})
    return res.data["episodes"], call


def segment_session(
    session_view: SessionView,
    backend: LLMBackend,
    *,
    manifest_sha256: str = "untracked",
    cache: SemanticCache | None = None,
    system_prompt: str = L2_SYSTEM_PROMPT,
    max_retries: int = 3,
    independent: bool = False,
) -> dict[str, Any]:
    """Run L2 segmentation + event detection on a `SessionView` with caching and 1..N validation."""
    p_sha = prompt_sha256(system_prompt)
    hit = get_cached_l2(session_view, backend, manifest_sha256=manifest_sha256, cache=cache,
                        system_prompt=system_prompt, independent=independent)
    if hit is not None:
        return hit

    plan = plan_l2_windows(session_view, system_prompt)
    # Single-window sessions already have a whole-session checkpoint and cannot
    # be partially complete. Keep their cache at that granularity.
    window_cache = cache if sum(len(run.get("windows", [])) for run in plan) > 1 else None
    all_raw_episodes = []
    call_meta = []
    for run in plan:
        if run["kind"] != "windows":
            all_raw_episodes.append(run["episode"])
            continue
        windows = []
        for window in run["windows"]:
            episodes, call = _segment_window(
                window, backend, session_key=session_view.session_key, manifest_sha256=manifest_sha256,
                cache=window_cache, p_sha=_window_prompt_sha256(system_prompt),
                system_prompt=system_prompt, max_retries=max_retries,
            )
            call_meta.append(call)
            windows.append((window["indices"], episodes))
        for ep in stitch_window_episodes(windows):
            all_raw_episodes.append({**ep, "evidence_status": "scorable"})

    final_episodes = _attach_episode_metadata(session_view, all_raw_episodes)
    session_errors = validate_l2_session(final_episodes, len(session_view.turns))
    if session_errors:
        raise RuntimeError(f"L2 session structural invariant failed for {session_view.target_key}: {session_errors}")

    return _finish_l2(session_view, backend, manifest_sha256, cache, p_sha, final_episodes, {"calls": call_meta},
                      independent=independent)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _input_digest(view: SessionView, manifest_sha: str) -> str:
    if manifest_sha == view.verified_snapshot_sha256:
        return _digest([manifest_sha, view.session_key])
    # A caller-supplied label or a holdout label alone does not identify the
    # submitted evidence. Bind these callers to the data presented to L2.
    return hashlib.sha256(_render_window_prompt(view, view.turns).encode()).hexdigest()


def _l2_cache_key(view: SessionView, independent: bool) -> str:
    # An explicit single-request comparison must not read or replace the
    # default batch result. Unbatched window receipts are already isolated.
    return _digest(["l2-single", view.session_key]) if independent else view.target_key


def _finish_l2(view, backend, manifest_sha, cache, p_sha, episodes, meta, *, independent=False):
    calls = meta["calls"]
    result = {
        "l2_spec_version": L2_SPEC_VERSION, "snapshot_manifest_sha256": manifest_sha,
        "requested_judge_model": backend.model_id, "judge_model": calls[-1]["model"] if calls else backend.model_id,
        "prompt_sha256": p_sha, "session_key": view.session_key, "total_turns": len(view.turns),
        "episodes": episodes,
    }
    if cache is not None:
        meta = {**meta, "input_sha256": _input_digest(view, manifest_sha), "payload_sha256": _digest(result)}
        cache.put(stage_kind="l2", manifest_sha256=manifest_sha, spec_version=L2_SPEC_VERSION,
                  judge_model=backend.cache_model_id, prompt_sha256=p_sha, target_key=_l2_cache_key(view, independent),
                  payload=result, meta=meta)
    return result


def _valid_l2_hit(view, result, meta, manifest_sha, model, p_sha, system_prompt):
    if (meta.get("payload_sha256") != _digest(result) or meta.get("input_sha256") != _input_digest(view, manifest_sha)
            or result.get("session_key") != view.session_key or result.get("total_turns") != len(view.turns)
            or result.get("requested_judge_model") != model or result.get("prompt_sha256") != p_sha
            or result.get("snapshot_manifest_sha256") != manifest_sha or result.get("l2_spec_version") != L2_SPEC_VERSION):
        return False
    calls = meta.get("calls")
    if not isinstance(calls, list) or any(not isinstance(c, dict) or not c.get("model") for c in calls):
        return False
    if result.get("judge_model") != (calls[-1]["model"] if calls else model):
        return False
    return valid_l2_episodes(view, result.get("episodes"), system_prompt=system_prompt)


def valid_l2_episodes(view: SessionView, episodes: list[dict], *, system_prompt: str = L2_SYSTEM_PROMPT) -> bool:
    """Verify stored coverage, gap isolation and all derived candidate/pointer identities."""
    if not isinstance(episodes, list):
        return False
    try:
        if any(type(ep["u_start"]) is not int or type(ep["u_end"]) is not int
               or not (1 <= ep["u_start"] <= ep["u_end"] <= len(view.turns)) for ep in episodes):
            return False
        if validate_l2_session(episodes, len(view.turns)):
            return False
        limit_rows = {ep["u_start"]: ep for ep in episodes if ep["evidence_status"] == "unscorable_input_limit"}
        if limit_rows:
            planned = {r["episode"]["u_start"]: r["episode"] for r in plan_l2_windows(view, system_prompt)
                       if r["kind"] == "input_limit"}
            if (planned.keys() != limit_rows.keys() or
                any(limit_rows[i].get("input_limit") != ep["input_limit"] for i, ep in planned.items())):
                return False
        for ep in episodes:
            turns = view.turns[ep["u_start"] - 1:ep["u_end"]]
            if ep["evidence_status"] == "unscorable_evidence_gap":
                if any(t.evidence_status != "unscorable_evidence_gap" for t in turns):
                    return False
            elif any(t.evidence_status != "scorable" for t in turns):
                return False
        # Revalidate each contiguous scored region as a window, preserving all original event invariants.
        span = []
        for ep in [*episodes, {"evidence_status": None}]:
            if ep["evidence_status"] == "scorable":
                span.append(ep)
            elif span:
                if validate_l2_window({"episodes": span}, list(range(span[0]["u_start"], span[-1]["u_end"] + 1))):
                    return False
                span = []
        # Rebuild all deterministic fields (including IDs, attribution guards,
        # candidate objects and context pointers) from this session's own events.
        return _attach_episode_metadata(view, episodes) == episodes
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def get_cached_l2(
    session_view: SessionView,
    backend: LLMBackend,
    *,
    manifest_sha256: str = "untracked",
    cache: SemanticCache | None = None,
    system_prompt: str = L2_SYSTEM_PROMPT,
    independent: bool = False,
) -> dict[str, Any] | None:
    if cache is None:
        return None
    hit = cache.get(
        stage_kind="l2",
        manifest_sha256=manifest_sha256,
        spec_version=L2_SPEC_VERSION,
        judge_model=backend.cache_model_id,
        prompt_sha256=prompt_sha256(system_prompt),
        target_key=_l2_cache_key(session_view, independent),
    )
    if hit is not None and _valid_l2_hit(session_view, *hit, manifest_sha256, backend.model_id, prompt_sha256(system_prompt), system_prompt):
        return hit[0]
    return None


def is_short_batchable_l2(session_view: SessionView) -> tuple[bool, int]:
    """Return `(batchable, prompt_chars)` for short, gap-free sessions suitable for multi-session L2 batching."""
    runs = _split_readable_and_gap_runs(session_view.turns)
    if len(runs) != 1 or runs[0][0] != "scorable":
        return False, 0
    turns = runs[0][1]
    if not turns or len(turns) > L2_BATCH_MAX_SESSION_TURNS:
        return False, 0
    prompt_len = len(_render_window_prompt(session_view, turns))
    return (prompt_len <= L2_BATCH_MAX_SESSION_CHARS), prompt_len


def pack_l2_work_units(views: list[SessionView]) -> list[list[SessionView]]:
    """Partition uncached sessions into single-session units and multi-session short batches."""
    singles: list[list[SessionView]] = []
    short_pool: list[tuple[int, SessionView]] = []

    for v in views:
        ok, plen = is_short_batchable_l2(v)
        if ok:
            short_pool.append((plen, v))
        else:
            singles.append([v])

    short_pool.sort(key=lambda item: (item[0], item[1].target_key))
    batches: list[list[SessionView]] = []
    cur: list[SessionView] = []
    cur_turns = 0
    cur_chars = 0

    for plen, v in short_pool:
        v_turns = len(v.turns)
        if cur and (
            len(cur) >= L2_BATCH_MAX_SESSIONS
            or cur_turns + v_turns > L2_BATCH_MAX_TOTAL_TURNS
            or cur_chars + plen > L2_BATCH_MAX_TOTAL_CHARS
        ):
            batches.append(cur)
            cur = []
            cur_turns = 0
            cur_chars = 0
        cur.append(v)
        cur_turns += v_turns
        cur_chars += plen
    if cur:
        batches.append(cur)

    # Run heavier/longer single sessions alongside batches (largest first minimizes tail latency).
    singles.sort(key=lambda grp: -len(grp[0].turns))
    return singles + batches


def segment_sessions_batch(
    session_views: list[SessionView],
    backend: LLMBackend,
    *,
    manifest_sha256: str = "untracked",
    cache: SemanticCache | None = None,
    system_prompt: str = L2_SYSTEM_PROMPT,
    max_retries: int = 2,
    errors_by_key: dict[str, str] | None = None,
    independent: bool = False,
) -> tuple[dict[str, dict[str, Any]], int, bool]:
    """Segment a batch of short sessions in ONE LLM call; decomposes to per-session cache and falls back cleanly on error.

    Returns `(results_by_target_key, work_units_attempted, used_fallback)`.
    With errors_by_key supplied, retain successful fallback siblings rather than
    raising and forcing the caller to repeat the whole batch.
    """
    p_sha = prompt_sha256(system_prompt)
    results: dict[str, dict[str, Any]] = {}
    uncached: list[SessionView] = []
    for v in session_views:
        cached = get_cached_l2(v, backend, manifest_sha256=manifest_sha256, cache=cache,
                               system_prompt=system_prompt, independent=independent)
        if cached is not None:
            results[v.target_key] = cached
        else:
            uncached.append(v)

    def singles(*, fallback: bool):
        calls = int(fallback)
        for view in uncached:
            if view.target_key in results:
                continue
            calls += 1
            try:
                results[view.target_key] = segment_session(
                    view, backend, manifest_sha256=manifest_sha256, cache=cache,
                    system_prompt=system_prompt, max_retries=max_retries, independent=independent,
                )
            except Exception as exc:
                if errors_by_key is None:
                    raise
                errors_by_key[view.target_key] = redact_text(str(exc))
        return results, calls, fallback

    if independent or len(uncached) <= 1:
        return singles(fallback=False)

    expected_by_key: dict[str, list[int]] = {}
    blocks = [
        f"以下是 {len(uncached)} 场彼此完全独立的短会话。请严格按完全相同的 L2 规范分别为每一场输出 `episodes`，"
        "并用原样 `session_key` 放回 `sessions[]`（严禁混用不同会话的轮号或漏掉任何一场）。"
    ]
    for v in uncached:
        expected_by_key[v.target_key] = [t.turn_index for t in v.turns]
        body = _render_window_prompt(v, v.turns)
        blocks.append(f'=== [SESSION session_key="{v.target_key}"] ===\n{body}\n=== [/SESSION] ===')
    user_prompt = "\n\n".join(blocks)

    batch_system = (
        system_prompt
        + "\n\n批处理输出补充：输入包含多场独立会话（由 SESSION 边界分隔），"
        '请输出 `{"sessions": [{"session_key": "...", "episodes": [...]}, ...]}`，确保每个 session_key 完整覆盖且互不串场。'
    )

    try:
        res = backend.complete_json(
            system_prompt=batch_system,
            user_prompt=user_prompt,
            schema=L2_BATCH_RESPONSE_SCHEMA,
            schema_name="l2_batch_segmentation",
            validator=lambda obj: validate_l2_batch(obj, expected_by_key),
            max_retries=max_retries,
        )
        by_key = {item["session_key"]: item["episodes"] for item in res.data["sessions"]}
        for v in uncached:
            raw_eps = [{**ep, "evidence_status": "scorable"} for ep in by_key[v.target_key]]
            final_episodes = _attach_episode_metadata(v, raw_eps)
            sess_errs = validate_l2_session(final_episodes, len(v.turns))
            if sess_errs:
                raise RuntimeError(f"Batch L2 structural invariant failed for {v.target_key}: {sess_errs}")
            meta = {"batched": True, "batch_size": len(uncached),
                    "calls": [{"model": res.model, "latency_ms": res.latency_ms, "attempts": res.attempts,
                               "usage": res.usage}]}
            results[v.target_key] = _finish_l2(v, backend, manifest_sha256, cache, p_sha, final_episodes, meta)
        return results, 1, False
    except NonRetryableLLMError:
        # A missing model or invalid login also rules out individual dispatches.
        raise
    except Exception:
        return singles(fallback=True)
