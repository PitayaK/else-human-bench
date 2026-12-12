"""L3 semantic capability judge (decision-time candidate-bound judgements)."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from copy import deepcopy
from typing import Any

from pipeline.redaction import REDACTION_VERSION, redact_text

from . import L3_RUBRIC_VERSION
from .cache import SemanticCache
from .candidates import build_candidate_checks
from .context_builder import SessionView, render_decision_history, repeated_input_notes
from .llm_client import CODEX_INPUT_CHAR_LIMIT, LLMBackend, codex_request_text
from .schemas import (
    CHECKS,
    EXCLUDED_ATTRIBUTIONS,
    L3_RESPONSE_SCHEMA,
    L3_WIRE_RESPONSE_SCHEMA,
    SCORED_VERDICTS,
    hydrate_l3_response,
    validate_l3_output,
    validate_finalized_checks,
)

L3_SYSTEM_PROMPT = """你是 else human bench 的 L3 语义能力判官（规范 v3.1 · 三档制）。
工具执行事实带有可见性标签：backend_returned_only 是决策前已完成的后台动作，未证实真人看过；ui_confirmed 表示已向人呈现。两者都不能单独证明真人已阅读、要求核验或批准。pending_at_turn_time 不含已完成结果。
你的职责是：针对 L2 已识别的单个工作弧（episode）以及其中客观发生的事件节点，只对给定候选考题（candidate_checks）给出严格结构化三档判定。

一、三档计分标尺与归因铁律（默认基准 BASIC，严格守住高阶与及格边界）
1. 五种合法 verdict：
   - **BASIC（0.5 分 · 默认及格基准）**：正常有效协作、没有犯低级错误、但未体现额外高杠杆动作（如把大概需求说清了但未定可检验标准、对助手提议的计划回“同意/按你说的写”、在助手选项里纯点名选一个、仅提笼统感受、轻量确认、或安装/调用现成 Skill）。
   - **STRONG（1.0 分 · 高阶扎实）**：满足下文各题明确列出的高杠杆条件时才给 STRONG；**双向纪律**：既绝不把“顺口同意/泛泛委托/调用现成工具”拔高成 STRONG，也绝不对已满足下文具体高阶条件的指令吹毛求疵降格成 BASIC！
   - **FAIL（0.0 分 · 明显失职/反模式）**：目标空泛矛盾、遗漏人当时已知的关键私有前提或高影响硬红线、只丢“不行再试一次”或接受治标掩盖补丁、非微小改动零验证盲目提交/发布、无标准把决策甩给助手、跨会话零脉络硬接。
   - **EXCLUDED_MODEL_ONLY（不进分母 · 隔离模型代考）**：只要该动作完全由助手/模型自行完成（如助手自主核验且没有人的核验或放行选择、助手自己发现看错表并修好、助手自己更新项目记忆或顺手复用流程），必须返回 `verdict="EXCLUDED_MODEL_ONLY"` 且 `actor_attribution="model_only_uncredited"`——**既不白送分，也不扣人 FAIL！**
   - **NO_OPPORTUNITY（仅限条件题 D1-C2 和 D3-C3）**：任务不依赖对话外私有前提，或无显性跨端/线上/受众/兼容外溢风险时使用。
2. 只评通用 AI 协作选择，严禁考领域专业知识（编程、编辑、研究、叙事、设计同等标准）。
3. 严禁把带 ATTRIBUTION_GUARD (possible_text_sources) 的上游 Agent 派单文本记为真人原创 D1-C1/C2。

二、12 条原子题三档判定锚点（STRONG=1.0 / BASIC=0.5 / FAIL=0.0）
- **D1-C1（目标与完成态清晰，触发 framing_request）**：
  * STRONG：真人说明对象和范围，并给出足以判断是否完成的条件。例如“把去年各季度营收和来源各列一栏”。简短的要求也可以直接界定完成态，探索任务可明确要验证的问题或比较依据。
  * BASIC：结合当时前文能够开工，完成标准仍宽泛。如“根据这份调研给我一版报告”，只指定报告、表格等产物名称不足以升档。仅同意助手的计划也属此档。
  * FAIL：目标仍无法辨认或要求互相冲突，迫使助手猜测。只依据委托时已能看到的要求判断。
- **D1-C2（必要前提与最小上下文）**：以发起请求时已有的前文、已提供材料和人当时掌握的私有前提为依据。涉及业务、受众、内部数据或项目要求时正常计分。
  * STRONG：人已提炼并明确给出助手无法自行获知的必要事实，或准确指向已有材料中的相应口径，使约束与任务对象可定位。
  * BASIC：人给出可用的背景或材料入口，但未提炼其中的关键前提或适用范围。
  * FAIL：任务有明确且重要的私有前提，当时已知且只能由人交代，人遗漏、误报或给出互相矛盾的指令。
  * NO_OPPORTUNITY：任务属于纯公共知识或自包含操作，无须额外私有前提。
- **D1-C3（红线与边界前置，触发 constrained_change）**：
  * STRONG：面对真实业务代码、线上配置、公开对外内容/视觉或不可逆动作，**真人主动事前交代**明确红线、兼容要求、禁区或风格规范，**或在助手草案基础上主动收紧并补充关键硬红线**；
  * BASIC：助手先列出完整边界方案后真人仅被动回一句“我同意/按你说的做”（未补充任何自有约束），或真人只提了很局部的软偏好；
  * FAIL：高影响改动完全未交代已知硬约束，或交付后才补提原本就存在的硬底线导致偏离返工。（看到原型后新产生的审美偏好不算漏说；装普通本地 skill 不苛求写回滚合同。）
- **D2-C1（用户提出批判追问时的质量，触发 unverified_claim_or_tradeoff）**：
  * STRONG：主动识别助手回复中的隐藏假设、外推漏洞或风险，并用真实数据、反例或严格口径直接校正结论；
  * BASIC：提出合理追问或表示怀疑，指出需要进一步解释的前提；
  * FAIL：面对明显存疑前提或助手提示的风险仍全盘照收推进。（助手同轮自查自纠用 EXCLUDED_MODEL_ONLY。）
- **D2-C2（故障现场与期望差清晰，触发 external_fault_report）**：
  * 只评首次实质报障，证据须引用该轮。可用之前已知的约定理解预期，不用后补材料或助手诊断提升原档。
  * STRONG：真人说清实际现象和预期，并给出可定位的截图、报错日志或复现路径。
  * BASIC：真人指出了现象或故障位置，缺少预期对照或复现线索，例如“导出页点了没反应”。
  * FAIL：已要求排查却只说“不行，帮我查”，没有可辨认的现象、位置或预期差。
- **D2-C3（跑偏纠偏与消减不确定性，触发 agent_drift_or_stall）**：
  * STRONG：果断打断跨轮空转，补充决定性新线索或提出能直接区分根因假设的最小检查，拒绝治标掩盖补丁；
  * BASIC：及时叫停跑偏方向并要求改换思路，但未补充新线索或诊断路径；
  * FAIL：任由助手跨轮空转、接受掩盖根因的硬截断/绕过补丁，或只情绪化重复“再试一次”。（助手同轮自行纠偏用 EXCLUDED_MODEL_ONLY。）
- **D3-C1（交付与放行核验）**：先问本次核验/放行是谁做的，再对人的实际选择分档。不得因为 L2 送来候选就推定人已批准。早先交代成品规格（包括边界输入应该怎样）与后来针对候选交付物要求执行核验是两个不同动作。
  * EXCLUDED_MODEL_ONLY（先判断归属）：若具体测试或审读由助手自主发起完成，真人只收悉、要求暂存、把审阅留待以后，没有要求这次核验、没有据以验收、更没有授权发布，判 EXCLUDED_MODEL_ONLY，归属 model_only_uncredited。确认“收到”只表示拿到产物。即使助手报告测试通过，或人早先详细规定过功能，也不构成真人验收。
  * STRONG：人具体审读、实测或核对并据以决策，或指定针对性检查及处置条件；看到问题后叫停、退回，与证据支持时授权放行同档。核验可以委托，不要求亲自跑命令或复述完整报告。
  * BASIC：助手已向人说明与当前改动和风险直接对应的具体核验内容及结果，并询问是否放行，真人用简短肯定答复或下令放行，即已根据所获报告决策。即使人没有亲自复测、没有重述检查内容、没有明说“我依据你的结果”，也不能以缺少人工核验扣 FAIL。亲自核验不是放行的必要条件。若人此前指定了针对性验收或停止条件，须结合前文按 STRONG 判断。仅看见后台在跑、助手只说“都好了”或某个不相关检查通过，不能据此推定人已取得所需依据。仍须回读所回应的问题；同意继续内部制作、收悉自测或暂存待阅均不属于真人放行。
  * FAIL：人明确授权高影响外部动作（生产部署、共享主线推送、对外发布或不可逆清理等），却没有与该风险相关的核验动作/依据；或者已知检查失败、关键条件未满足仍要求放行。笼统的“已完成”、无关工具成功、只核过提交状态均不能替代必要核验。必须能从当时证据指出人批准了什么及涉及什么后果；内部扩写、选择创作方向或继续修改本身不能按盲推扣 FAIL。
- **D3-C2（用户提出修改反馈时的质量，触发 revision_feedback）**：
  * 每个修改对象分别判断，证据须引用该对象的反馈轮。同一对象合看多轮，重复次数不升降档。其他对象的好意见不能替本项得分。
  * STRONG：能精准指出具体问题，或给出可直接执行的改法、替换标准或真实参考。一次定位就足够，如“第三段把发言人写反了”。有明确圈选的批注可定位，不要求同时给出改法。
  * BASIC：有粗略方向但定位或改法不够具体，如“整体太长，精简点”。重复同类方向仍为基础。
  * FAIL：全程没有明确方向，如“感觉怪怪的，再好看点”，或要求相互矛盾无法执行。
- **D3-C3（边界与连带影响把关，触发 delivery_or_release_gate，条件题）**：
  * STRONG：越过表面主路径，**真人主动检查、追问或点出至少 1 项真实存在的跨端/跨角色/未登录/多语言/受众/兼容/数据连带边界风险**即判 STRONG（**不要求真人在本段内把全部关联风险逐一修完闭环，也不因助手同时核查了其他边界就降格为 BASIC**）；
  * BASIC：边界风险完全由助手先提醒，真人仅随口“嗯/好”顺带确认；
  * FAIL：忽略业务/线上/对外上下文中已显露的明显连带风险或既有约定；
  * EXCLUDED_MODEL_ONLY：显性边界风险完全由助手自行发现并闭环，真人未介入；
  * NO_OPPORTUNITY：常规本地小操作或无显性外溢风险。
- **D4-C1（关键取舍与有条件放权，触发 decision_fork）**：
  * STRONG：**满足以下任一条即判 STRONG**：(a) 真人自主拍板/否决方向，并给出具体落地框架、提纲、删留范围或核心理由（如选定主标题并给出副标题与提纲、明确砍掉某条线锁死范围，**不要求额外长篇展开权衡理由**）；或 (b) **先说清目标、判断条件或风险边界后再有条件放权**（`actor_attribution="human_conditional_delegation"`）；
  * BASIC：仅在助手列出的候选方案中纯点名选一个（如“选 B 吧”，`actor_attribution="human_selected_ai_proposal"`）或简短说“先暂缓”，既未展开取舍理由也未补充具体范围/删留/边界条件；
  * FAIL：把缺乏标准的产品/发布/高风险决策直接甩给助手（“我不知道，你决定”）。
- **D5-C1（方法沉淀、复用与迭代，触发 method_reuse_opportunity）**：
  * STRONG：真人提炼出可供其他任务使用的原创方法，或结合实测迭代升级、因实测偏离而有理弃用既有方法。文件、具名工具和手动重输的具体指令同一标准；
  * BASIC：安装现成外部 Skill、主动调用已有方法，或把同一套具体指令用于独立可比任务或不同批次，未见新沉淀或迭代。手动重输与调用模板等价，无须保存文件、命名或声明复用；
  * FAIL：机械照搬与本次已知约束明显冲突的过时方法。未保存文件、重新键入或缺少旧记录均不能据此扣分；
  * PRIOR_INPUT_MATCH 只提示文字重合。仅文件名或文字不同、通用口令、相同素材与同一任务重试均不能证明复用，重复次数也不提高档位；
  * **EXCLUDED_MODEL_ONLY**：纯属客户端自动读取 `CLAUDE.md`/`AGENTS.md` 或助手自主更新项目记忆/自主复用流程，真人并未要求或介入——**绝不扣 FAIL 也绝不加分！**
- **D5-C2（跨会话有效接续，触发 cross_session_handoff）**：
  * STRONG：新会话前 2 轮主动带入交接文档/具体路径 + 已锁定的结论与边界 + 清晰的下一步入口；
  * BASIC：点出了具体对象名、任务主题或部分前序线索，让助手在工作区内能补查接上（缺交接路径或已锁定结论）；
  * FAIL：明确接着上一场干活却连具体对象/任务线索都未给出（只说“继续上次的”），迫使新会话从零摸索或反问。

输出必须是严格 JSON。每个候选（包括条件题）须原样返回其 candidate_id、check_id、event_type 与 target，各一次。target 可能是程序分配的对象引用，依据同一决策时点的原文判断，引用按原值返回。每条判定必须提供准确的 evidence_turns（EXCLUDED_MODEL_ONLY/NO_OPPORTUNITY 可为空列表）和极简 reason（限 25 字以内一句话定性，严禁抄写长原话）。"""


_L3_RUBRIC_START = re.compile(r"(?m)^二、12 条原子题[^\n]*\n")
_L3_RUBRIC_END = re.compile(r"(?m)^输出必须是严格 JSON。")
_L3_CHECK_HEADING = re.compile(r"(?m)^- \*\*(D\d+-C\d+)(?=（)[^\n]*\n")
_L3_LEGACY_ECHO = (
    "每个候选（包括条件题）须原样返回其 candidate_id、check_id、event_type 与 target，各一次。"
    "target 可能是程序分配的对象引用，依据同一决策时点的原文判断，引用按原值返回。"
)
_L3_WIRE_ECHO = (
    "每个候选（包括条件题）各返回一次。每条 checks 只输出 candidate_id、verdict、"
    "actor_attribution、evidence_turns、reason。candidate_id 须原样返回本决策包的短编号。"
    "target 可能是程序分配的对象引用，依据同一决策时点的原文判断。"
    "程序按短编号补齐 check_id、event_type、target。"
)


def slice_l3_rubric(system_prompt: str, check_ids: Iterable[str]) -> str:
    """Keep the original shared text and the complete blocks for the requested checks."""
    requested = set(check_ids)
    if not requested or not requested <= CHECKS.keys():
        raise ValueError("L3 rubric slicing requires known candidate check IDs")

    start = _L3_RUBRIC_START.search(system_prompt)
    end = _L3_RUBRIC_END.search(system_prompt, start.end()) if start else None
    if not start or not end:
        raise ValueError("L3 rubric boundaries not found")
    headings = list(_L3_CHECK_HEADING.finditer(system_prompt, start.end(), end.start()))
    if len(headings) != len(CHECKS) or {heading[1] for heading in headings} != CHECKS.keys():
        raise ValueError("L3 rubric must contain exactly one block for every check")

    parts = [system_prompt[:headings[0].start()]]
    for index, heading in enumerate(headings):
        stop = headings[index + 1].start() if index + 1 < len(headings) else end.start()
        body = system_prompt[heading.end():stop]
        if any(line.strip() and not line.startswith("  ") for line in body.splitlines()):
            raise ValueError("L3 rubric contains shared text between check blocks")
        if heading[1] in requested:
            parts.append(system_prompt[heading.start():stop])
    parts.append(system_prompt[end.start():])
    return "".join(parts)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _compact_l3_prompt(check_ids: Iterable[str]) -> str:
    sliced = slice_l3_rubric(L3_SYSTEM_PROMPT, check_ids)
    if sliced.count(_L3_LEGACY_ECHO) != 1:
        raise ValueError("L3 rubric is missing its original candidate echo instructions")
    return sliced.replace(_L3_LEGACY_ECHO, _L3_WIRE_ECHO, 1)


def legacy_l3_prompt_sha256() -> str:
    """Fingerprint the original full-rubric protocol for existing host manifests."""
    payload = f"L3:{L3_RUBRIC_VERSION}:{REDACTION_VERSION}:{L3_SYSTEM_PROMPT}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def prompt_sha256(system_prompt: str = L3_SYSTEM_PROMPT) -> str:
    parts = ["L3", L3_RUBRIC_VERSION, REDACTION_VERSION, system_prompt, L3_RESPONSE_SCHEMA]
    if system_prompt == L3_SYSTEM_PROMPT:
        parts.extend(("sliced-compact-v2", _L3_LEGACY_ECHO, _L3_WIRE_ECHO, L3_WIRE_RESPONSE_SCHEMA))
    return _digest(parts)[:16]


def group_candidates_by_decision(episode: dict, candidates: list[dict]) -> list[tuple[int, list[dict]]]:
    """The final event turn identifies the observed human choice or response."""
    groups: dict[int, list[dict]] = {}
    for item in candidates:
        cutoff = max(item.get("event_turn_indices") or [episode["u_end"]])
        groups.setdefault(cutoff, []).append(item)
    return sorted(groups.items())


def decision_point_id(episode_uid: str, cutoff: int) -> str:
    """Identify a scoring unit without changing its source arc or candidate IDs."""
    return f"{episode_uid}/decision/{cutoff}"


def _packet_ids(canonical_group: list[dict]) -> dict[str, str]:
    """A short ID is local to this decision item; durable IDs never leave the coordinator."""
    return {f"C{i}": c["candidate_id"] for i, c in enumerate(canonical_group, 1)}


def _restore_packet_ids(rows, bindings):
    # Caller has checked exact coverage, target, type, and evidence against the wire manifest.
    return [{**row, "candidate_id": bindings[row["candidate_id"]]} for row in rows]


def _prepare_decision_input(
    session_view: SessionView,
    episode: dict,
    candidates: list[dict],
) -> tuple[list[dict], str, set[int]]:
    groups = group_candidates_by_decision(episode, candidates)
    if len(groups) > 1:
        raise ValueError("L3 candidates with distinct decision cutoffs require independent requests")
    cutoff_idx = groups[0][0] if groups else episode["u_end"]
    if not episode["u_start"] <= cutoff_idx <= episode["u_end"]:
        raise ValueError("L3 decision cutoff is outside the episode")
    cutoff = session_view.turn_by_index(cutoff_idx)
    if cutoff is None:
        raise ValueError("L3 decision cutoff is outside the session")
    pointers = episode.get("context_pointers") or {}
    ancestors = {r[0] for r in cutoff.prior_evidence} if cutoff.as_of_submission else None
    omitted = [idx for idx in pointers.get("omitted_input_limit_turns", []) if idx < episode["u_start"]
               and (ancestors is None or (session_view.turn_by_index(idx)
                                          and session_view.turn_by_index(idx).event_id in ancestors))]
    # The default three-turn lookback can miss earlier evidence explicitly
    # referenced by this decision. Do not inherit pointers from other cutoffs.
    prev = {idx for idx in pointers.get("prev_turn_indices", []) if idx < episode["u_start"]}
    prev.update(idx for row in candidates for idx in row.get("event_turn_indices", ())
                if idx < episode["u_start"])
    indices = [("PREV_CONTEXT", idx) for idx in sorted(prev.difference(omitted))]
    indices.extend(("MAIN_TURN", idx) for idx in range(episode["u_start"], cutoff_idx + 1))
    turns = []
    for role, idx in indices:
        t = session_view.turn_by_index(idx)
        if t and (ancestors is None or idx == cutoff_idx or t.event_id in ancestors):
            turns.append((role, t))
    visible = {t.turn_index for _, t in turns}
    # Avoid advertising evidence from other branches in the wire manifest.
    candidates = [
        {**row, "event_turn_indices": [i for i in row["event_turn_indices"] if i in visible]}
        if "event_turn_indices" in row else row
        for row in candidates
    ]
    history = render_decision_history(turns, cutoff=cutoff)
    routing, prompt = _wire_decision_packet(session_view, episode, candidates, cutoff_idx, omitted, history)
    if omitted and len(codex_request_text(L3_SYSTEM_PROMPT, prompt)) > CODEX_INPUT_CHAR_LIMIT:
        # A machine block responsible for an isolated turn can be reached again via
        # an earlier readable human turn. Discard only implicated machine blocks,
        # transparently, largest first. The person's instructions stay in evidence.
        implicated = {(r.event_id, r.execution) for idx in omitted
                      if (turn := session_view.turn_by_index(idx)) is not None
                      for r in turn.prior_evidence if r.execution}
        implicated.update((r.event_id, r.execution) for _, t in turns for r in t.prior_evidence
                          if r.source_index in omitted and r.execution)
        hidden = set()
        for receipt in sorted(implicated, key=lambda r: (-len(r[1]), r[0], r[1])):
            hidden.add(receipt)
            history = render_decision_history(turns, cutoff=cutoff, omit_prior_receipts=hidden)
            routing, prompt = _wire_decision_packet(session_view, episode, candidates, cutoff_idx, omitted, history)
            if len(codex_request_text(L3_SYSTEM_PROMPT, prompt)) <= CODEX_INPUT_CHAR_LIMIT:
                break
    return routing, prompt, visible


def _wire_decision_packet(session_view, episode, candidates, cutoff_idx, omitted, history):
    routing = []
    for number, candidate in enumerate(candidates, 1):
        public = {k: candidate[k] for k in ("check_id", "check_name", "event_type",
                                             "conditional", "event_turn_indices") if k in candidate}
        public["candidate_id"] = f"C{number}"
        if "target" in candidate:
            target = candidate["target"]
            if not any(target in block for block in history):
                # An L2 label may describe a later outcome. Only the local map sees that label.
                identity = json.dumps([episode["ep_uid"], target], ensure_ascii=False).encode()
                target = "object-" + hashlib.sha256(identity).hexdigest()[:24]
            public["target"] = target
        routing.append(public)
    parts = [
        f"工作弧元信息: ep_uid={episode['ep_uid']}, client={session_view.client}, "
        f"stage={episode['stage']}, turns={episode['u_start']}..{cutoff_idx}",
        "待判定候选考题（仅对下列候选考题输出判定）:\n" + json.dumps(routing, ensure_ascii=False, indent=2),
    ]
    reuse_indices = {i for c in candidates if c.get("check_id") == "D5-C1"
                     for i in c.get("event_turn_indices", ()) if i <= cutoff_idx}
    if reuse_indices:
        parts.extend(repeated_input_notes([t for t in session_view.turns if t.turn_index in reuse_indices]))
    if omitted:
        parts.append(f"已记录的输入限制：前文第 {omitted} 轮完整输入超限，未附该轮，其余可见真人前文保留；"
                     "不得据此断言此前没有交代条件。")
    if session_view.source_blind_spots:
        parts.append(f"采集盲区提示: {', '.join(session_view.source_blind_spots)}")
    if cutoff_idx in session_view.project_openings:
        parts.append("来源边界：当前 Claude Project 的历史指令未导出。仅按独立可见的真人委托评 D1。"
                     "明确说明所要交付的对象、但选择标准较笼统，按 D1-C1 的 BASIC 锚点判；"
                     "不能仅凭未重述项目目标或红线判 FAIL，也不可猜测隐藏规则替人加分。"
                     "若已附材料，须区分已提交而正文未呈现与确实未提供；可见的真实风险与明确冲突仍按原标尺。")
    parts += history
    return routing, redact_text("\n\n".join(parts))


def _render_episode_prompt(session_view: SessionView, episode: dict, candidates: list[dict]) -> tuple[str, set[int]]:
    _, prompt, valid = _prepare_decision_input(session_view, episode, candidates)
    return prompt, valid


def _decision_inputs(view: SessionView, episode: dict, candidates: list[dict]):
    for cutoff, group in group_candidates_by_decision(episode, candidates):
        routing, prompt, visible = _prepare_decision_input(view, episode, group)
        yield cutoff, routing, prompt, visible


def _episode_cache_key(ep_uid: str, inputs: list) -> str:
    # The rendered input includes the candidate manifest, human text and causal evidence.
    return f"{ep_uid}:{_digest([(cutoff, group, prompt, sorted(turns)) for cutoff, group, prompt, turns in inputs])}"


def _read_decision_checkpoint(cache, key, cutoff, candidates, valid_turns):
    hit = cache.get(**key)
    if hit is None:
        return None
    payload, meta = hit
    call = meta.get("call")
    if (not isinstance(call, dict) or call.get("cutoff") != cutoff
            or not isinstance(call.get("model"), str) or not call["model"]
            or type(call.get("attempts")) is not int or call["attempts"] < 1
            or meta.get("checkpoint_sha256") != _digest([key, payload, call])
            or validate_l3_output(payload, candidates, valid_turns)):
        return None
    return payload, call


def _judge_decision(
    backend: LLMBackend,
    *,
    cutoff: int,
    candidates: list[dict],
    bindings: dict[str, str],
    valid_turns: set[int],
    system_prompt: str,
    user_prompt: str,
    manifest_sha256: str,
    cache: SemanticCache | None,
    max_retries: int,
) -> tuple[dict, dict, bool]:
    compact = system_prompt == L3_SYSTEM_PROMPT
    schema = deepcopy(L3_WIRE_RESPONSE_SCHEMA if compact else L3_RESPONSE_SCHEMA)
    schema["properties"]["checks"]["items"]["properties"]["candidate_id"]["enum"] = list(bindings)
    if compact:
        system_prompt = _compact_l3_prompt(row["check_id"] for row in candidates)
    if cache is not None:
        key = dict(
            stage_kind="l3_decision",
            manifest_sha256=manifest_sha256,
            spec_version=L3_RUBRIC_VERSION,
            judge_model=backend.cache_model_id,
            prompt_sha256=prompt_sha256(system_prompt),
            target_key=_digest([backend.backend_name, "l3_judgement", cutoff, user_prompt, schema,
                                candidates, bindings, sorted(valid_turns)]),
        )
        hit = _read_decision_checkpoint(cache, key, cutoff, candidates, valid_turns)
        if hit is not None:
            payload, call = hit
            return payload, call, True

    def canonical_payload(payload):
        return hydrate_l3_response(payload, candidates) if compact else payload

    res = backend.complete_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema=schema,
        schema_name="l3_judgement",
        validator=lambda obj: validate_l3_output(canonical_payload(obj), candidates, valid_turns),
        max_retries=max_retries,
    )
    payload = canonical_payload(res.data)
    if validate_l3_output(payload, candidates, valid_turns):
        raise ValueError("L3 response does not match the complete decision candidate manifest")
    call = {"cutoff": cutoff, "model": res.model, "latency_ms": res.latency_ms,
            "attempts": res.attempts, "usage": res.usage}
    if cache is not None:
        cache.put(**key, payload=payload, meta={"call": call, "checkpoint_sha256": _digest([key, payload, call])})
    return payload, call, False


def _empty_episode_judgement(episode: dict, model_id: str, p_sha: str) -> dict[str, Any]:
    return {
        "l3_rubric_version": L3_RUBRIC_VERSION,
        "ep_uid": episode["ep_uid"],
        "stage": episode.get("stage"),
        "evidence_status": episode.get("evidence_status", "scorable"),
        "judge_model": model_id,
        "prompt_sha256": p_sha,
        "checks": [],
        "excluded_model_only": [],
        "not_triggered": [],
    }


def _finalize_episode_judgement(
    episode: dict,
    raw_checks: list[dict],
    *,
    canonical_candidates: list[dict],
    judge_model: str,
    p_sha: str,
) -> dict[str, Any]:
    scored_checks = []
    excluded_model_only = []
    not_triggered = []
    local_targets = {c["candidate_id"]: c["target"] for c in canonical_candidates}
    for row in raw_checks:
        # The raw worker row has already passed exact validation against its decision-time packet.
        c = {**row, "target": local_targets[row["candidate_id"]]}
        if c["verdict"] == "NO_OPPORTUNITY":
            not_triggered.append(c)
        elif c["verdict"] == "EXCLUDED_MODEL_ONLY" or c.get("actor_attribution") in EXCLUDED_ATTRIBUTIONS:
            excluded_model_only.append({**c, "verdict": "EXCLUDED_MODEL_ONLY"})
        elif c["verdict"] in SCORED_VERDICTS:
            scored_checks.append(c)
    return {
        "l3_rubric_version": L3_RUBRIC_VERSION,
        "ep_uid": episode["ep_uid"],
        "stage": episode.get("stage"),
        "evidence_status": episode.get("evidence_status", "scorable"),
        "judge_model": judge_model,
        "prompt_sha256": p_sha,
        "checks": scored_checks,
        "excluded_model_only": excluded_model_only,
        "not_triggered": not_triggered,
    }


def _as_decision_point(record: dict, episode_uid: str, cutoff: int) -> dict:
    return {**record, "ep_uid": decision_point_id(episode_uid, cutoff),
            "source_ep_uid": episode_uid, "decision_cutoff": cutoff}


def finalize_decision_judgement(
    episode: dict,
    cutoff: int,
    raw_checks: list[dict],
    *,
    canonical_candidates: list[dict],
    judge_model: str,
    p_sha: str,
) -> dict[str, Any]:
    """Write accepted checks from this cutoff with the decision's scoring identity."""
    group = dict(group_candidates_by_decision(episode, canonical_candidates)).get(cutoff)
    if not group:
        raise ValueError("Unknown decision cutoff in L3 candidate manifest")
    record = _finalize_episode_judgement(episode, raw_checks, canonical_candidates=group,
                                        judge_model=judge_model, p_sha=p_sha)
    return _as_decision_point(record, episode["ep_uid"], cutoff)


def judge_decision_point(
    session_view: SessionView,
    episode: dict,
    cutoff: int,
    backend: LLMBackend,
    *,
    manifest_sha256: str = "untracked",
    cache: SemanticCache | None = None,
    system_prompt: str = L3_SYSTEM_PROMPT,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Judge only this cutoff, retaining the original L2 context and candidates."""
    groups = dict(group_candidates_by_decision(episode, build_candidate_checks(session_view, episode)))
    group = groups.get(cutoff)
    if not group:
        raise ValueError("Unknown decision cutoff in L3 candidate manifest")
    candidates, prompt, valid_turns = _prepare_decision_input(session_view, episode, group)
    p_sha = prompt_sha256(system_prompt)

    # A stock one-point arc may already have a complete legacy receipt.
    if cache is not None and len(groups) == 1:
        inputs = [(cutoff, candidates, prompt, valid_turns)]
        ep_uid = episode["ep_uid"]
        hit = cache.get(stage_kind="l3", manifest_sha256=manifest_sha256, spec_version=L3_RUBRIC_VERSION,
                        judge_model=backend.cache_model_id, prompt_sha256=p_sha, target_key=_episode_cache_key(ep_uid, inputs))
        if hit is not None and _valid_cached_episode(hit[0], episode, group, inputs):
            return _as_decision_point({**hit[0], "llm_calls": 0}, ep_uid, cutoff)

    bindings = _packet_ids(group)
    payload, call, cached = _judge_decision(
        backend, cutoff=cutoff, candidates=candidates, bindings=bindings, valid_turns=valid_turns,
        system_prompt=system_prompt, user_prompt=prompt, manifest_sha256=manifest_sha256,
        cache=cache, max_retries=max_retries,
    )
    result = finalize_decision_judgement(episode, cutoff, _restore_packet_ids(payload["checks"], bindings),
                                         canonical_candidates=group, judge_model=call["model"], p_sha=p_sha)
    if validate_finalized_checks(result, group, valid_turns):
        raise ValueError("Restored L3 verdicts do not match the decision candidate manifest")
    result["llm_calls"] = 0 if cached else call["attempts"]
    return result


def judge_episode(
    session_view: SessionView,
    episode: dict,
    backend: LLMBackend,
    *,
    manifest_sha256: str = "untracked",
    cache: SemanticCache | None = None,
    system_prompt: str = L3_SYSTEM_PROMPT,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Judge all triggered candidate checks for a single L2 episode."""
    ep_uid = episode["ep_uid"]
    candidates = build_candidate_checks(session_view, episode)
    p_sha = prompt_sha256(system_prompt)
    if not candidates:
        return _empty_episode_judgement(episode, backend.model_id, p_sha)

    inputs = list(_decision_inputs(session_view, episode, candidates))
    target_key = _episode_cache_key(ep_uid, inputs)

    if cache is not None:
        hit = cache.get(
            stage_kind="l3",
            manifest_sha256=manifest_sha256,
            spec_version=L3_RUBRIC_VERSION,
            judge_model=backend.cache_model_id,
            prompt_sha256=p_sha,
            target_key=target_key,
        )
        if hit is not None and _valid_cached_episode(hit[0], episode, candidates, inputs):
            return {**hit[0], "llm_calls": 0}

    raw_checks = []
    calls = []
    attempts = 0
    decision_cache = cache if len(inputs) > 1 else None
    canonical_groups = dict(group_candidates_by_decision(episode, candidates))
    for cutoff, group, user_prompt, valid_turns in inputs:
        bindings = _packet_ids(canonical_groups[cutoff])
        payload, call, cached = _judge_decision(
            backend, cutoff=cutoff, candidates=group, bindings=bindings, valid_turns=valid_turns,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            manifest_sha256=manifest_sha256,
            cache=decision_cache,
            max_retries=max_retries,
        )
        raw_checks.extend(_restore_packet_ids(payload["checks"], bindings))
        calls.append({**call, "cached": True} if cached else call)
        if not cached:
            attempts += call["attempts"]
    model = calls[-1]["model"]
    result = _finalize_episode_judgement(episode, raw_checks, canonical_candidates=candidates, judge_model=model, p_sha=p_sha)
    if not _valid_cached_episode(result, episode, candidates, inputs):
        raise ValueError("Restored L3 verdicts do not match the complete canonical candidate manifest")
    result["llm_calls"] = attempts
    if cache is not None:
        cache.put(
            stage_kind="l3",
            manifest_sha256=manifest_sha256,
            spec_version=L3_RUBRIC_VERSION,
            judge_model=backend.cache_model_id,
            prompt_sha256=p_sha,
            target_key=target_key,
            payload=result,
            meta={"calls": calls},
        )
    return result


def _valid_cached_episode(record: dict, episode: dict, candidates: list[dict], inputs: list) -> bool:
    groups = dict(group_candidates_by_decision(episode, candidates))
    valid = {c["candidate_id"]: turns for cutoff, _, _, turns in inputs for c in groups[cutoff]}
    return (isinstance(record, dict) and record.get("ep_uid") == episode["ep_uid"]
            and not validate_finalized_checks(record, candidates, valid))


def plan_l3_work_units(
    views_and_l2s: list[tuple[SessionView, dict]],
    backend: LLMBackend,
    *,
    manifest_sha256: str = "untracked",
    cache: SemanticCache | None = None,
    system_prompt: str = L3_SYSTEM_PROMPT,
) -> tuple[dict[str, dict[str, Any]], list[list[tuple[SessionView, list[tuple[dict, list[dict]]]]]]]:
    """Resolve cached/empty episodes, then schedule a separate worker for each remaining arc."""
    p_sha = prompt_sha256(system_prompt)
    pre_resolved = {}
    units = []
    for view, l2_result in views_and_l2s:
        for episode in l2_result.get("episodes", []):
            uid = episode["ep_uid"]
            candidates = build_candidate_checks(view, episode)
            if not candidates:
                pre_resolved[uid] = _empty_episode_judgement(episode, backend.model_id, p_sha)
                continue
            if cache is not None:
                inputs = list(_decision_inputs(view, episode, candidates))
                hit = cache.get(
                    stage_kind="l3", manifest_sha256=manifest_sha256, spec_version=L3_RUBRIC_VERSION,
                    judge_model=backend.cache_model_id, prompt_sha256=p_sha, target_key=_episode_cache_key(uid, inputs),
                )
                if hit and _valid_cached_episode(hit[0], episode, candidates, inputs):
                    pre_resolved[uid] = {**hit[0], "llm_calls": 0}
                    continue
            units.append([(view, [(episode, candidates)])])
    return pre_resolved, units


def judge_l3_work_unit(
    groups: list[tuple[SessionView, list[tuple[dict, list[dict]]]]],
    backend: LLMBackend,
    *,
    manifest_sha256: str = "untracked",
    cache: SemanticCache | None = None,
    system_prompt: str = L3_SYSTEM_PROMPT,
    max_retries: int = 2,
) -> tuple[dict[str, dict[str, Any]], int, bool]:
    """Keep every decision's evidence isolated, including in explicitly batched legacy callers."""
    judgements = {}
    calls = 0
    for view, episodes in groups:
        for episode, _candidates in episodes:
            judgement = judge_episode(
                view, episode, backend, manifest_sha256=manifest_sha256, cache=cache,
                system_prompt=system_prompt, max_retries=max_retries,
            )
            judgements[episode["ep_uid"]] = judgement
            calls += judgement.get("llm_calls", 0)
    return judgements, calls, False


def judge_session(
    session_view: SessionView,
    l2_result: dict,
    backend: LLMBackend,
    *,
    manifest_sha256: str = "untracked",
    cache: SemanticCache | None = None,
    system_prompt: str = L3_SYSTEM_PROMPT,
    max_retries: int = 3,
    batch_episodes: bool = False,
) -> dict[str, Any]:
    """Run L3 judging across all scorable episodes of a segmented session."""
    if not batch_episodes:
        episode_judgements = [
            judge_episode(
                session_view,
                ep,
                backend,
                manifest_sha256=manifest_sha256,
                cache=cache,
                system_prompt=system_prompt,
                max_retries=max_retries,
            )
            for ep in l2_result.get("episodes") or []
        ]
    else:
        resolved, units = plan_l3_work_units(
            [(session_view, l2_result)],
            backend,
            manifest_sha256=manifest_sha256,
            cache=cache,
            system_prompt=system_prompt,
        )
        for unit in units:
            judged_map, _calls, _fb = judge_l3_work_unit(
                unit,
                backend,
                manifest_sha256=manifest_sha256,
                cache=cache,
                system_prompt=system_prompt,
                max_retries=min(max_retries, 2),
            )
            resolved.update(judged_map)
        episode_judgements = [resolved[ep["ep_uid"]] for ep in l2_result.get("episodes") or []]
    return {
        "l3_rubric_version": L3_RUBRIC_VERSION,
        "snapshot_manifest_sha256": manifest_sha256,
        "session_key": session_view.session_key,
        "source_blind_spots": list(session_view.source_blind_spots),
        "episodes": episode_judgements,
    }
