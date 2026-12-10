#!/usr/bin/env python3
"""Build a clean, shareable, self-contained HTML (and optional PDF) report from Phase 2 results."""
from __future__ import annotations

import html
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.cli_diagnostics import RedactingArgumentParser, run_cli
from pipeline.redaction import redact_data, redact_text
from semantic.submission import load_bound_snapshot
from semantic.scoring import (
    dimension_status_description,
    graduation_description,
    sampling_description,
    sampling_design_label,
)

CLIENT_LABELS = {
    "codex": "Codex",
    "claude_code": "Claude Code",
    "kimi_code": "Kimi Code",
    "claude_chat": "Claude 网页版",
    "chatgpt": "ChatGPT 网页版",
    "antigravity_app": "Antigravity",
    "qclaw": "QClaw",
    "claude_cowork": "Claude Cowork",
    "opencode": "OpenCode",
    "cue": "Cue",
    "deepseek_dsh": "DeepSeek",
    "manus": "Manus",
    "gemini_desktop": "Gemini 桌面端",
}

CHECK_COACHING = {
    "D1-C1": {
        "strength": "开工时通常能界定清楚对象、范围与可检验的完成标准，减少 AI 猜意图返工。",
        "gap": "下达委托时常停留在“帮我看看/改一下”的宽泛目标，把完成标准留给 AI 自行发挥。",
        "habit_title": "开工前补一句“做到什么样算完”",
        "habit_body": "不用写长文档，在委托末尾加一句可检验的完成态或结构预期，能直接省掉一轮返工。",
    },
    "D1-C2": {
        "strength": "善于主动提炼并提供 AI 无法自知的关键私有背景、真实数据或精准参考素材。",
        "gap": "部分任务遗漏了只有你掌握的私有前提或受众背景，迫使 AI 反问或按错误假设开工。",
        "habit_title": "把关键私有前提放在第一轮",
        "habit_body": "受众是谁、哪份数据为准、有哪些已有约束，提前贴齐最小必要上下文，避免 AI 盲猜。",
    },
    "D1-C3": {
        "strength": "面对真实业务代码、线上配置或不可逆变更，能提前交代红线、兼容边界与禁区。",
        "gap": "高影响改动前偶尔少说一句红线或兼容边界，交付后才补提原本就存在的底线导致返工。",
        "habit_title": "高风险开工前多说半句“不要做什么”",
        "habit_body": "删文件先定保留清单；改核心代码/配置先写兼容禁区；写对外内容先划定禁区和语气红线。",
    },
    "D2-C1": {
        "strength": "面对 AI 回复里的隐藏假设或估算漏洞，能敏锐质疑并用事实/反例及时校正。",
        "gap": "遇到 AI 抛出未经证实的结论或明显权衡时，偶尔照单全收而未追问前提依据。",
        "habit_title": "遇到估算或断言多追问一句依据",
        "habit_body": "看到 AI 给出关键数字、结论或架构权衡时，随口确认“前提是什么、有没有反例”。",
    },
    "D2-C2": {
        "strength": "报告异常或期望差时线索清楚，能同时给齐实际现象、预期结果与可定位的复现信息。",
        "gap": "反馈故障时偶尔偏简略，缺少完整现象与预期对照，拉长了 AI 排查定位的回合。",
        "habit_title": "报故障带齐“实际 vs 预期 + 现场”",
        "habit_body": "一次给全报错片段/截图、实际表现和期望结果，比反复说“还是不行”快得多。",
    },
    "D2-C3": {
        "strength": "AI 陷入错误方向空转或提出治标补丁时，能果断打断并给出区分根因的新线索。",
        "gap": "AI 跨轮跑偏或卡壳时，偶尔让它继续空转重试，或接受了掩盖根因的临时绕过方案。",
        "habit_title": "连续两轮没进展就先叫停换诊断路径",
        "habit_body": "打断空转，要求 AI 先做最小隔离验证定位根因，拒绝只掩盖表象的硬截断补丁。",
    },
    "D3-C1": {
        "strength": "放行、提交或外发前把关严谨，习惯亲自实测审读或根据当时可见的针对性检查决定放行或叫停。",
        "gap": "部分非微小改动在未做针对性核验、甚至助手提示未验证的情况下即直接下令提交或定稿。",
        "habit_title": "推送 / 定稿前多问一句“哪一段没真测”",
        "habit_body": "非微小改动放行前，确认至少跑过一次针对性验证或亲自抽查关键路径，再执行提交/发布。",
    },
    "D3-C2": {
        "strength": "验收修改反馈极度精准，能直接定位到具体元素、段落或根因并给出可落地的改法。",
        "gap": "迭代挑刺时偶尔偏抽象（如“感觉不对/再优化下”），未指明具体部位或调整方向。",
        "habit_title": "挑刺落到具体位置与替换标准",
        "habit_body": "指出“哪一段/哪一栏不妥 + 希望往什么方向改”，让每一轮修改都能一次收敛。",
    },
    "D3-C3": {
        "strength": "放行前不止看主路径，能主动排查跨端、权限、受众、兼容或数据同步等连带边界风险。",
        "gap": "聚焦主路径交付时，偶尔忽略上下文里已显露的跨端、受众或连带兼容影响。",
        "habit_title": "定稿前顺手扫一眼边界与连带影响",
        "habit_body": "问一句“未登录/移动端/老数据/外部读者看到会怎样”，花 10 秒防住大半线上意外。",
    },
    "D4-C1": {
        "strength": "决策主权稳健，在关键取舍中能给出理由拍板，或先立清判断条件与风险边界再有条件放权。",
        "gap": "在方案或发布取舍上偶尔把缺乏标准的决策直接甩给 AI，或仅做简短挑选未交代取舍原则。",
        "habit_title": "放权时顺带交代“判断条件与底线”",
        "habit_body": "不必事事亲力亲为，只需告诉 AI“按什么标准二选一、触碰哪条红线必须停下来问我”。",
    },
    "D5-C1": {
        "strength": "具备跨会话资产意识，能主动把有效套路沉淀为 Skill/脚本/模板并在后续复用迭代。",
        "gap": "高频同类任务仍多靠每次临时手敲提示词，尚未把已跑通的套路沉淀成可复用模板或规范。",
        "habit_title": "重复做三次的套路沉淀成小模板",
        "habit_body": "把反复手敲的风格要求、检查清单或工作流存成简短模板/Skill，后续一句话调用并迭代。",
    },
    "D5-C2": {
        "strength": "新开会话接续旧工作时脉络扎实，能主动带入交接文档路径、已定结论与清晰入口。",
        "gap": "跨会话承接旧任务时常直接说“接着上次改”，依赖 AI 自行翻找历史状态而缺少交接锚点。",
        "habit_title": "跨会话接力第一句带“三件套”",
        "habit_body": "新会话开场一句话带清：上次已定结论 + 本次只动哪一块 + 先读哪份文档或路径。",
    },
}


def _describe_dimension_dynamic(dim_id: str, d: dict, all_checks: dict) -> str:
    """Generate a concise, honest, user-agnostic plain-Chinese interpretation for any user's dimension."""
    n = int(d.get("n") or 0)
    sc = d.get("raw_score_pct")
    if sc is None:
        return f"{dimension_status_description(d)}。实际判定 {n} 题。"

    dim_checks = [
        (cid, info)
        for cid, info in all_checks.items()
        if info.get("dimension") == dim_id and (info.get("n") or 0) > 0 and info.get("score_pct") is not None
    ]
    dim_checks.sort(key=lambda kv: kv[1]["score_pct"])
    weakest = dim_checks[0] if dim_checks else None
    strongest = dim_checks[-1] if dim_checks else None

    if sc >= 78:
        lead = f"显著强项（高阶占比 {d['strong']/n*100:.0f}%，仅 {d['fail']} 次失职）。"
    elif sc >= 65:
        lead = f"表现稳健扎实（高阶 {d['strong']} / 及格 {d['basic']} / 失败 {d['fail']}）。"
    elif sc >= 52:
        lead = f"整体在及格线以上，但高阶动作仍有明显拉升空间（高阶 {d['strong']} / 及格 {d['basic']} / 失败 {d['fail']}）。"
    else:
        lead = f"当前主要短板之一（高阶 {d['strong']} / 及格 {d['basic']} / 失败 {d['fail']}），是最值得优先补齐的提分点。"

    detail = ""
    if weakest and strongest and weakest[0] != strongest[0]:
        detail = f"其中「{strongest[1]['name']}」最稳（{strongest[1]['score_pct']:.1f}%），「{weakest[1]['name']}」相对偏弱（{weakest[1]['score_pct']:.1f}%）。"
    elif weakest:
        detail = CHECK_COACHING.get(weakest[0], {}).get("strength" if sc >= 70 else "gap", "")
    return lead + detail

_SWIFT_HTML_TO_PDF = r"""
import AppKit
import Foundation
import WebKit

let args = CommandLine.arguments
guard args.count >= 3 else { exit(2) }
let htmlURL = URL(fileURLWithPath: args[1])
let pdfURL = URL(fileURLWithPath: args[2])

class PDFRenderer: NSObject, WKNavigationDelegate {
    let webView: WKWebView
    let pdfURL: URL
    let window: NSWindow
    init(pdfURL: URL) {
        self.pdfURL = pdfURL
        let rect = NSRect(x: 0, y: 0, width: 794, height: 1123)
        self.window = NSWindow(contentRect: rect, styleMask: [], backing: .buffered, defer: false)
        let cfg = WKWebViewConfiguration()
        self.webView = WKWebView(frame: rect, configuration: cfg)
        super.init()
        self.webView.navigationDelegate = self
    }
    func start(_ url: URL) {
        webView.loadFileURL(url, allowingReadAccessTo: url.deletingLastPathComponent())
    }
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) {
            let printInfo = NSPrintInfo()
            printInfo.paperSize = NSSize(width: 595.28, height: 841.89) // A4
            printInfo.topMargin = 26
            printInfo.bottomMargin = 26
            printInfo.leftMargin = 26
            printInfo.rightMargin = 26
            printInfo.isHorizontallyCentered = true
            printInfo.isVerticallyCentered = false
            printInfo.horizontalPagination = .fit
            printInfo.verticalPagination = .automatic
            printInfo.jobDisposition = .save
            printInfo.dictionary()[NSPrintInfo.AttributeKey.jobSavingURL] = self.pdfURL

            let op = webView.printOperation(with: printInfo)
            op.showsPrintPanel = false
            op.showsProgressPanel = false
            op.runModal(
                for: self.window,
                delegate: self,
                didRun: #selector(self.didRun(_:success:contextInfo:)),
                contextInfo: nil
            )
        }
    }
    @objc func didRun(_ op: NSPrintOperation, success: Bool, contextInfo: UnsafeMutableRawPointer?) {
        exit(success ? 0 : 1)
    }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        fputs("Load error: \(error)\n", stderr)
        exit(1)
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let renderer = PDFRenderer(pdfURL: pdfURL)
renderer.start(htmlURL)
app.run()
"""


def _fmt_int(n: int | float | None) -> str:
    if n is None:
        return "—"
    return f"{int(round(n)):,}"


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:.1f}%"


def _fmt_tokens(n: int | None) -> str:
    if not n:
        return "—"
    if n >= 1e8:
        return f"{n / 1e8:.1f} 亿"
    if n >= 1e4:
        return f"{n / 1e4:.1f} 万"
    return f"{n:,}"


def _compute_breakdowns(eval_dir: Path, snap_dir: Path | None) -> dict:
    rep = json.loads((eval_dir / "score_report.json").read_text(encoding="utf-8"))
    with (eval_dir / "l2_episodes.jsonl").open(encoding="utf-8") as fh:
        l2s = [json.loads(l) for l in fh if l.strip()]
    with (eval_dir / "l3_judgements.jsonl").open(encoding="utf-8") as fh:
        l3s = [json.loads(l) for l in fh if l.strip()]

    card = rep.get("m_layer_context") or {}
    sess_meta: dict[tuple[str, str], dict] = {}
    if snap_dir:
        rows, _, verified = load_bound_snapshot(rep, snap_dir, project_session=lambda s: {
            "key": (s["client"], s["session_id"]), "started_at": s.get("started_at"),
            "turns": len(s.get("turns") or []),
        })
        if verified:
            sess_meta = {row["key"]: row for row in rows}
            manifest_file = snap_dir / "manifest.json"
            card_file = snap_dir / "card_summary.json"
            if manifest_file.is_file() and card_file.is_file():
                expected = (json.loads(manifest_file.read_bytes()).get("files", {})
                            .get("card_summary.json", {}).get("sha256"))
                data = card_file.read_bytes()
                if expected and hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("Report card does not match the snapshot manifest")
                if expected:
                    card = json.loads(data)

    by_client = defaultdict(lambda: {"points": 0.0, "weight": 0.0, "sess": 0, "turns": 0, "s": 0, "b": 0, "f": 0, "ex": 0})
    by_month = defaultdict(lambda: {"points": 0.0, "weight": 0.0, "sess": 0, "s": 0, "b": 0, "f": 0})
    cond_deleg = {"STRONG": 0, "BASIC": 0, "FAIL": 0}
    ai_select = {"STRONG": 0, "BASIC": 0, "FAIL": 0}

    l3_by_key = {tuple(s["session_key"]): s for s in l3s}
    for s2 in l2s:
        s3 = l3_by_key.get(tuple(s2["session_key"]), {})
        cl, sid = s2["session_key"]
        by_client[cl]["sess"] += 1
        by_client[cl]["turns"] += s2.get("total_turns", 0)
        month = (sess_meta.get((cl, sid), {}).get("started_at") or "")[:7]
        if month:
            by_month[month]["sess"] += 1
        for ep in s3.get("episodes") or []:
            by_client[cl]["ex"] += len(ep.get("excluded_model_only") or [])
            for c in ep.get("checks") or []:
                v = c.get("verdict")
                if v not in ("STRONG", "BASIC", "FAIL"):
                    continue
                k = "s" if v == "STRONG" else ("b" if v == "BASIC" else "f")
                weight = ep.get("inclusion_weight", 1.0)
                points = weight * {"s": 1.0, "b": 0.5, "f": 0.0}[k]
                by_client[cl]["points"] += points
                by_client[cl]["weight"] += weight
                by_client[cl][k] += 1
                if month:
                    by_month[month]["points"] += points
                    by_month[month]["weight"] += weight
                    by_month[month][k] += 1
                attr = c.get("actor_attribution")
                if attr == "human_conditional_delegation":
                    cond_deleg[v] += 1
                elif attr == "human_selected_ai_proposal":
                    ai_select[v] += 1

    client_rows = []
    for cl, st in sorted(by_client.items(), key=lambda kv: -(kv[1]["s"] + kv[1]["b"] + kv[1]["f"])):
        n = st["s"] + st["b"] + st["f"]
        score = (st["points"] / st["weight"] * 100.0) if n else None
        client_rows.append(
            {
                "client": cl,
                "label": CLIENT_LABELS.get(cl, cl),
                "sessions": st["sess"],
                "turns": st["turns"],
                "n": n,
                "score": round(score, 1) if score is not None else None,
                "strong": st["s"],
                "basic": st["b"],
                "fail": st["f"],
                "excluded": st["ex"],
            }
        )

    month_rows = []
    for m in sorted(by_month):
        st = by_month[m]
        n = st["s"] + st["b"] + st["f"]
        if n == 0:
            continue
        score = st["points"] / st["weight"] * 100.0
        month_rows.append(
            {
                "month": m,
                "short": m[5:] + "月",
                "sessions": st["sess"],
                "n": n,
                "score": round(score, 1),
            }
        )

    return {
        "report": rep,
        "card": card,
        "clients": client_rows,
        "months": month_rows,
        "cond_deleg": cond_deleg,
        "ai_select": ai_select,
    }


def _svg_dimensions_chart(dims: dict) -> str:
    width, row_h, pad_top, pad_left, pad_right = 720, 44, 24, 184, 72
    chart_w = width - pad_left - pad_right
    ordered = sorted(
        ("D1", "D2", "D3", "D4", "D5"),
        key=lambda k: -(dims[k]["raw_score_pct"] if dims[k].get("raw_score_pct") is not None else -1.0),
    )
    height = pad_top + row_h * len(ordered) + 12

    def x_of(pct: float) -> float:
        return pad_left + max(0.0, min(100.0, pct)) / 100.0 * chart_w

    lines = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="五维能力得分条形图" '
        f'style="display:block;max-width:{width}px;height:auto;">'
    ]
    for tick, lbl in ((50, "50 及格锚点"), (70, "70 高阶参考"), (85, "85 大师线")):
        tx = x_of(tick)
        lines.append(
            f'<line x1="{tx:.1f}" y1="{pad_top - 4}" x2="{tx:.1f}" y2="{height - 8}" '
            f'stroke="#E4E4E7" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        lines.append(
            f'<text x="{tx:.1f}" y="13" text-anchor="middle" font-size="10.5" fill="#71717A">{lbl}</text>'
        )

    for idx, dim_id in enumerate(ordered):
        d = dims[dim_id]
        pct = d.get("raw_score_pct")
        y = pad_top + idx * row_h + 6
        bar_h = 20
        lines.append(
            f'<text x="0" y="{y + 14}" font-size="12.5" font-weight="600" fill="#18181B">'
            f'{dim_id} · {html.escape(d["name"])}</text>'
        )
        if pct is None:
            label = html.escape(dimension_status_description(d))
            lines.append(f'<text x="{pad_left}" y="{y + 14}" font-size="12">{label}</text>')
            continue
        bar_w = max(2.0, pct / 100.0 * chart_w)
        bar_color = "#1D4ED8" if pct >= 75 else ("#2563EB" if pct >= 68 else "#475569")
        lines.append(
            f'<rect x="{pad_left}" y="{y}" width="{chart_w}" height="{bar_h}" rx="5" fill="#F4F4F5"/>'
        )
        lines.append(
            f'<rect x="{pad_left}" y="{y}" width="{bar_w:.1f}" height="{bar_h}" rx="5" fill="{bar_color}"/>'
        )
        lines.append(
            f'<text x="{pad_left + chart_w + 10}" y="{y + 14}" font-size="13" font-weight="700" fill="#18181B">'
            f'{_fmt_pct(d.get("raw_score_pct"))}</text>'
        )
        sub = f'高阶 {d["strong"]} · 及格 {d["basic"]} · 失败 {d["fail"]}（共 {d["n"]} 题）'
        lines.append(
            f'<text x="{pad_left}" y="{y + bar_h + 12}" font-size="10" fill="#71717A">{sub}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def _svg_monthly_chart(months: list[dict]) -> str:
    if len(months) < 2:
        return ""
    width, height = 720, 212
    pad_l, pad_r, pad_t, pad_b = 46, 28, 26, 38
    x_inset = 22
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    y_min = min(45.0, max(0.0, min(m["score"] for m in months) - 10.0))
    y_max = max(90.0, min(100.0, max(m["score"] for m in months) + 10.0))
    max_n = max(m["n"] for m in months) or 1

    def x_at(i: int) -> float:
        inner_w = plot_w - 2 * x_inset
        return pad_l + x_inset + (i / (len(months) - 1)) * inner_w

    def y_at(v: float) -> float:
        clamped = max(y_min, min(y_max, v))
        return pad_t + (1.0 - (clamped - y_min) / (y_max - y_min)) * plot_h

    lines = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="2026 年度月度能力趋势图" '
        f'style="display:block;max-width:{width}px;height:auto;">'
    ]
    for tick in (50, 60, 70, 80, 90):
        if tick < y_min or tick > y_max:
            continue
        ty = y_at(tick)
        stroke = "#CBD5E1" if tick == 70 else "#F1F5F9"
        dash = ' stroke-dasharray="4,3"' if tick == 70 else ""
        lines.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" '
            f'stroke="{stroke}" stroke-width="1"{dash}/>'
        )
        lines.append(
            f'<text x="{pad_l - 8}" y="{ty + 4:.1f}" text-anchor="end" font-size="10.5" fill="#71717A">{tick}%</text>'
        )

    bar_w = max(14, (plot_w - 2 * x_inset) / len(months) * 0.34)
    for i, m in enumerate(months):
        cx = x_at(i)
        bh = (m["n"] / max_n) * 32.0
        by = pad_t + plot_h - bh
        lines.append(
            f'<rect x="{cx - bar_w/2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="#E2E8F0"/>'
        )

    pts = [(x_at(i), y_at(m["score"])) for i, m in enumerate(months)]
    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area_pts = f"{pts[0][0]:.1f},{pad_t + plot_h:.1f} " + poly_pts + f" {pts[-1][0]:.1f},{pad_t + plot_h:.1f}"
    lines.append(f'<polygon points="{area_pts}" fill="#2563EB" fill-opacity="0.08"/>')
    lines.append(
        f'<polyline points="{poly_pts}" fill="none" stroke="#2563EB" stroke-width="2.5" '
        f'stroke-linejoin="round" stroke-linecap="round"/>'
    )

    for i, (m, (cx, cy)) in enumerate(zip(months, pts)):
        lines.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="#FFFFFF" stroke="#2563EB" stroke-width="2.5"/>'
        )
        ly = cy - 11 if cy > pad_t + 18 else cy + 17
        lines.append(
            f'<text x="{cx:.1f}" y="{ly:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#18181B">'
            f'{m["score"]:.1f}%</text>'
        )
        lines.append(
            f'<text x="{cx:.1f}" y="{height - 18}" text-anchor="middle" font-size="11" fill="#52525B">'
            f'{html.escape(m["short"])}</text>'
        )
        lines.append(
            f'<text x="{cx:.1f}" y="{height - 4}" text-anchor="middle" font-size="9.5" fill="#A1A1AA">n={m["n"]}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def _svg_client_fairness(clients: list[dict]) -> str:
    major = [c for c in clients if c["n"] >= 30 and c["score"] is not None]
    if not major:
        major = [c for c in clients if c["n"] > 0 and c["score"] is not None][:5]
    if not major:
        return ""
    width, row_h, pad_l, pad_r, pad_t = 720, 32, 114, 206, 10
    chart_w = width - pad_l - pad_r
    height = pad_t + row_h * len(major) + 10

    lines = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="主力客户端得分一致性对比" '
        f'style="display:block;max-width:{width}px;height:auto;">'
    ]
    for idx, c in enumerate(major):
        y = pad_t + idx * row_h + 6
        is_web = c["client"] in {"claude_chat", "chatgpt"}
        fill = "#0D9488" if is_web else "#3B82F6"
        tag = "纯网页" if is_web else "CLI/Agent"
        bw = max(2.0, c["score"] / 100.0 * chart_w)
        lines.append(
            f'<text x="0" y="{y + 13}" font-size="12.5" font-weight="600" fill="#18181B">'
            f'{html.escape(c["label"])}</text>'
        )
        lines.append(f'<rect x="{pad_l}" y="{y}" width="{chart_w}" height="17" rx="4" fill="#F4F4F5"/>')
        lines.append(f'<rect x="{pad_l}" y="{y}" width="{bw:.1f}" height="17" rx="4" fill="{fill}"/>')
        lines.append(
            f'<text x="{pad_l + chart_w + 10}" y="{y + 13}" font-size="12" fill="#27272A">'
            f'<tspan font-weight="700">{c["score"]:.1f}%</tspan> · {c["n"]:,} 题 ({tag})</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines)


def _tier_label(score: float) -> str:
    if score >= 85:
        return "顶级协作大师"
    if score >= 65:
        return "重度高阶 AI 协作者"
    if score >= 45:
        return "日常熟手"
    return "AI 协作入门者"


def render_html(data: dict, *, title: str = "2026 年度 AI 协作能力报告") -> str:
    data = redact_data(data)
    title = redact_text(title)
    rep = data["report"]
    card = data["card"]
    comp = rep["composite"]
    cov = rep["coverage"]
    dims = rep["dimensions"]
    checks = rep["checks"]
    clients = data["clients"]
    months = data["months"]
    cond_deleg = data["cond_deleg"]

    final_score = comp.get("final_score_pct")
    graduated = comp.get("graduation_status") == "graduated"
    tier_name = _tier_label(final_score) if graduated and final_score is not None else None
    m1 = card.get("使用规模") or {}
    m2 = card.get("指令与执行") or {}
    m4 = card.get("并行工作") or {}
    m5 = card.get("积累与复用") or {}
    date_span = m1.get("实际观测首末日期") or ["—", "—"]

    # Dynamic check references for 100% numeric consistency across prose & tables
    c_d3c2 = checks.get("D3-C2", {})
    c_d4c1 = checks.get("D4-C1", {})
    c_d2c3 = checks.get("D2-C3", {})
    c_d1c3 = checks.get("D1-C3", {})
    c_d5c2 = checks.get("D5-C2", {})
    c_d3c1 = checks.get("D3-C1", {})
    c_d3c3 = checks.get("D3-C3", {})

    # 12-check table rows
    check_rows_html = []
    for cid, info in checks.items():
        n = info["n"]
        sc = info.get("score_pct")
        if n > 0:
            s_w = info["strong"] / n * 100
            b_w = info["basic"] / n * 100
            f_w = info["fail"] / n * 100
        else:
            s_w = b_w = f_w = 0.0
        sc_str = _fmt_pct(sc)
        badge_cls = "tag-strong" if (sc or 0) >= 78 else ("tag-weak" if (sc or 0) < 62 else "tag-mid")
        ex_note = (
            f' <span class="muted">（另隔离 {info["excluded_model_only"]} 题纯模型行为）</span>'
            if info.get("excluded_model_only")
            else ""
        )
        check_rows_html.append(
            f"""<tr>
              <td><span class="mono">{cid}</span></td>
              <td>{html.escape(info['name'])}{ex_note}</td>
              <td class="num"><span class="score-pill {badge_cls}">{sc_str}</span></td>
              <td>
                <div class="stack-bar" title="高阶 {info['strong']} / 及格 {info['basic']} / 失败 {info['fail']}">
                  <span class="seg-s" style="width:{s_w:.1f}%"></span>
                  <span class="seg-b" style="width:{b_w:.1f}%"></span>
                  <span class="seg-f" style="width:{f_w:.1f}%"></span>
                </div>
              </td>
              <td class="num muted">{info['strong']} / {info['basic']} / {info['fail']}</td>
            </tr>"""
        )

    ordered_dims = sorted(
        ("D1", "D2", "D3", "D4", "D5"),
        key=lambda k: -(dims[k].get("raw_score_pct") if dims[k].get("raw_score_pct") is not None else -1.0),
    )
    dim_notes_html = []
    for dim_id in ordered_dims:
        d = dims[dim_id]
        dim_notes_html.append(
            f"""<div class="dim-note-card">
              <div class="dim-note-head">
                <strong>{dim_id} · {html.escape(d['name'])}</strong>
                <span class="dim-score">{_fmt_pct(d.get('raw_score_pct'))}</span>
              </div>
              <p>{html.escape(_describe_dimension_dynamic(dim_id, d, checks))}</p>
            </div>"""
        )

    # Dynamic top-3 strengths and top-3 improvement levers for ANY user
    triggered_checks = [
        (cid, info)
        for cid, info in checks.items()
        if (info.get("n") or 0) > 0 and info.get("score_pct") is not None
    ]
    preferred_checks = [pair for pair in triggered_checks if pair[1]["n"] >= 2] or triggered_checks
    top_strengths = sorted(preferred_checks, key=lambda kv: (-kv[1]["score_pct"], -kv[1]["strong"]))[:3]
    top_gaps = sorted(
        preferred_checks,
        key=lambda kv: (kv[1]["score_pct"], -kv[1]["fail"], -kv[1]["n"]),
    )[:3]

    strength_items_html = []
    for cid, info in top_strengths:
        coach = CHECK_COACHING.get(cid, {})
        extra = ""
        if cid == "D4-C1" and sum(cond_deleg.values()) > 0:
            ctot = sum(cond_deleg.values())
            cpct = round(cond_deleg["STRONG"] / ctot * 100, 0)
            extra = f" 其中 {ctot} 次有条件放权达高阶比例 {cpct:.0f}%。"
        strength_items_html.append(
            f"<li><strong>{html.escape(info['name'])}（{cid} · {_fmt_pct(info.get('score_pct'))}）</strong>："
            f"共 {_fmt_int(info.get('n'))} 次有效机会中 {_fmt_int(info.get('strong'))} 次高阶、{_fmt_int(info.get('fail'))} 次失职。"
            f"{html.escape(coach.get('strength', ''))}{extra}</li>"
        )
    if not strength_items_html:
        strength_items_html.append("<li>当前样本有效考题偏少，待积累更多协作记录后呈现稳定优势。</li>")

    gap_items_html = []
    habit_cards_html = []
    for idx_g, (cid, info) in enumerate(top_gaps, 1):
        coach = CHECK_COACHING.get(cid, {})
        gap_items_html.append(
            f"<li><strong>{html.escape(info['name'])}（{cid} · {_fmt_pct(info.get('score_pct'))}）</strong>："
            f"共 {_fmt_int(info.get('n'))} 次机会中 {_fmt_int(info.get('fail'))} 次失职、{_fmt_int(info.get('basic'))} 次仅止于及格。"
            f"{html.escape(coach.get('gap', ''))}</li>"
        )
        habit_cards_html.append(
            f"""<div class="habit-card">
              <strong>{idx_g}. {html.escape(coach.get('habit_title', info['name']))}</strong>
              {html.escape(coach.get('habit_body', ''))}
            </div>"""
        )
    if not gap_items_html:
        gap_items_html.append("<li>当前样本尚未暴露明显高频短板。</li>")

    # Dynamic one-sentence headline callout
    top_dim_names = [
        f"{dims[d]['name']}（{_fmt_pct(dims[d].get('raw_score_pct'))}）"
        for d in ordered_dims[:2]
        if dims[d].get("raw_score_pct") is not None
    ]
    gap_briefs = [f"{info['name']}（{_fmt_pct(info.get('score_pct'))}）" for _cid, info in top_gaps[:2]]
    callout_html = (
        f"<strong>一句话结论：</strong>当前处于<strong>{tier_name}</strong>区间"
        + (f"——核心优势在<strong>{'、'.join(top_dim_names)}</strong>" if top_dim_names else "")
        + (f"；最直接的提分杠杆在<strong>{'与'.join(gap_briefs)}</strong>。" if gap_briefs else "。")
    )

    if tier_name is None:
        callout_html = html.escape(graduation_description(comp))

    first_month = months[0] if months else None
    last_month = months[-1] if months else None
    month_span_title = (
        f"{first_month['month']} – {last_month['month']}"
        if first_month and last_month and first_month["month"] != last_month["month"]
        else (first_month["month"] if first_month else "阶段趋势")
    )
    if first_month and last_month and first_month["month"] != last_month["month"]:
        delta_m = last_month["score"] - first_month["score"]
        verb = "逐步抬升至" if delta_m >= 2.0 else ("略有回落至" if delta_m <= -2.0 else "整体稳定在")
        growth_text = (
            f"从 {first_month['month']} 的 <strong>{first_month['score']:.1f}%</strong> {verb} "
            f"{last_month['month']} 的 <strong>{last_month['score']:.1f}%</strong>（评判模型全程看不到会话日期，纯由交互质量自然呈现）。"
        )
    else:
        growth_text = "当前样本时间跨度较短，待积累更多月份后展示趋势。"

    routing_info = rep.get("routing") or {}
    exec_mode_label = routing_info.get("execution_mode")
    exec_mode_str = f" · 模式 <code>{html.escape(str(exec_mode_label))}</code>" if exec_mode_label else ""

    cond_total = sum(cond_deleg.values())
    cond_strong_pct = round(cond_deleg["STRONG"] / cond_total * 100, 1) if cond_total else 0.0
    grad_note = (
        f"五维等权综合分 · 已过 {comp.get('graduation_threshold', 50)} 题毕业线"
        if graduated
        else f"样本进度折算综合分 · 实测 {comp['total_valid_checks']} 题"
    )

    score_label = f"{final_score:.1f}<span>/ 100</span>" if final_score is not None else "未评分"
    score_marker = ""
    if graduated and final_score is not None:
        marker_left = max(4.0, min(96.0, final_score))
        score_marker = (f'<div class="scale-marker-label" style="left:{marker_left:.1f}%">本次 {final_score:.1f}</div>'
                        f'<div class="scale-marker" style="left:{marker_left:.1f}%"></div>')
    elif final_score is None:
        grad_note = html.escape(graduation_description(comp))
    scale_html = f"""<div class="scale-wrap">
        <div class="scale-bar">{score_marker}</div>
        <div class="scale-ticks">
          <div><strong>15–30</strong>轻度检索用户</div>
          <div><strong>45–55</strong>日常熟手 · 及格</div>
          <div><strong>65–78</strong>重度高阶玩家</div>
          <div><strong>85–93</strong>顶级协作大师</div>
        </div>
      </div>""" if score_marker else ""
    cost_usd = m1.get("已定价部分估算金额（美元）")
    cost_str = f"约 ${cost_usd:,.0f}" if isinstance(cost_usd, (int, float)) else "—"

    hero_subtitle_html = html.escape(sampling_description(rep) or
        f"覆盖 {cov['sessions_evaluated']} 场会话、{cov['total_turns']} 轮，得到 {comp['total_valid_checks']} 道有效判定。")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>else human bench · {html.escape(title)}</title>
<style>
  :root {{
    --bg: #FAF9F6;
    --surface: #FFFFFF;
    --ink: #18181B;
    --ink-2: #3F3F46;
    --muted: #71717A;
    --border: #E4E4E7;
    --accent: #2563EB;
    --strong: #059669;
    --basic: #D97706;
    --fail: #DC2626;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
    line-height: 1.68;
    font-size: 14.5px;
    -webkit-font-smoothing: antialiased;
  }}
  .page {{
    max-width: 820px;
    margin: 0 auto;
    padding: 36px 26px 56px;
  }}
  header.hero {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 30px 32px 26px;
    margin-bottom: 22px;
  }}
  .eyebrow {{
    font-size: 11.5px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 6px;
  }}
  h1 {{
    margin: 0 0 8px;
    font-size: 25px;
    line-height: 1.3;
    font-weight: 700;
    color: var(--ink);
  }}
  .subtitle {{
    margin: 0 0 22px;
    color: var(--ink-2);
    font-size: 14px;
  }}
  .hero-score-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 24px;
    align-items: center;
    padding-top: 18px;
    border-top: 1px solid var(--border);
  }}
  .big-score-box {{
    min-width: 162px;
  }}
  .big-score {{
    font-size: 50px;
    font-weight: 800;
    line-height: 1.05;
    letter-spacing: -0.02em;
    color: var(--accent);
  }}
  .big-score span {{
    font-size: 19px;
    font-weight: 600;
    color: var(--muted);
    margin-left: 4px;
  }}
  .big-score-cap {{
    font-size: 12px;
    color: var(--muted);
    margin-top: 5px;
  }}
  .scale-wrap {{
    flex: 1;
    min-width: 280px;
  }}
  .scale-bar {{
    position: relative;
    height: 12px;
    border-radius: 999px;
    background: linear-gradient(90deg, #E4E4E7 0%, #CBD5E1 42%, #93C5FD 68%, #2563EB 92%, #1E3A8A 100%);
    margin: 24px 0 10px;
  }}
  .scale-marker {{
    position: absolute;
    top: -6px;
    transform: translateX(-50%);
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: #FFFFFF;
    border: 4px solid var(--accent);
    box-shadow: 0 1px 4px rgba(0,0,0,0.16);
  }}
  .scale-marker-label {{
    position: absolute;
    top: -25px;
    transform: translateX(-50%);
    font-size: 11.5px;
    font-weight: 700;
    color: var(--accent);
    white-space: nowrap;
  }}
  .scale-ticks {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    font-size: 11px;
    color: var(--muted);
    gap: 6px;
  }}
  .scale-ticks div strong {{
    display: block;
    color: var(--ink-2);
    font-weight: 600;
  }}
  section {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 18px;
  }}
  h2 {{
    margin: 0 0 12px;
    font-size: 17.5px;
    font-weight: 700;
    color: var(--ink);
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  h2 .sec-num {{
    font-size: 11.5px;
    font-weight: 700;
    color: var(--accent);
    background: #EFF6FF;
    padding: 2px 8px;
    border-radius: 999px;
  }}
  h3 {{
    margin: 16px 0 8px;
    font-size: 14.5px;
    font-weight: 700;
    color: var(--ink);
  }}
  p {{
    margin: 0 0 10px;
    color: var(--ink-2);
  }}
  .callout {{
    background: #F8FAFC;
    border-left: 3px solid var(--accent);
    padding: 12px 15px;
    border-radius: 0 8px 8px 0;
    font-size: 13.8px;
    color: var(--ink-2);
    margin: 14px 0 0;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 10px;
  }}
  .kpi {{
    background: #FAF9F6;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 14px;
  }}
  .kpi-val {{
    font-size: 19.5px;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.2;
  }}
  .kpi-lbl {{
    font-size: 11.8px;
    color: var(--muted);
    margin-top: 3px;
    line-height: 1.45;
  }}
  .dim-notes-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
    margin-top: 14px;
  }}
  .dim-note-card {{
    background: #FAF9F6;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 13px;
  }}
  .dim-note-card:last-child:nth-child(odd) {{
    grid-column: 1 / -1;
  }}
  .dim-note-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 3px;
    font-size: 13px;
  }}
  .dim-score {{
    font-weight: 700;
    color: var(--accent);
  }}
  .dim-note-card p {{
    margin: 0;
    font-size: 12.5px;
    line-height: 1.55;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.2px;
    margin-top: 8px;
  }}
  th, td {{
    padding: 8px 8px;
    border-bottom: 1px solid #F1F5F9;
    text-align: left;
    vertical-align: middle;
  }}
  th {{
    font-size: 11.8px;
    font-weight: 600;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
  }}
  td.num, th.num {{
    text-align: right;
    white-space: nowrap;
  }}
  .mono {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
    color: var(--ink-2);
  }}
  .muted {{
    color: var(--muted);
    font-size: 11.8px;
  }}
  .score-pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 12.2px;
  }}
  .tag-strong {{ background: #ECFDF5; color: #047857; }}
  .tag-mid {{ background: #EFF6FF; color: #1D4ED8; }}
  .tag-weak {{ background: #FEF2F2; color: #B91C1C; }}
  .stack-bar {{
    display: flex;
    height: 10px;
    width: 126px;
    border-radius: 999px;
    overflow: hidden;
    background: #F4F4F5;
  }}
  .seg-s {{ background: var(--strong); }}
  .seg-b {{ background: #F59E0B; }}
  .seg-f {{ background: var(--fail); }}
  .legend {{
    display: flex;
    gap: 16px;
    font-size: 12px;
    color: var(--muted);
    margin: 4px 0 4px;
  }}
  .legend span {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .dot {{
    width: 9px;
    height: 9px;
    border-radius: 50%;
    display: inline-block;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-top: 8px;
  }}
  .insight-box {{
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 15px 17px;
    background: #FAF9F6;
  }}
  .insight-box.strength {{ border-top: 3px solid var(--strong); }}
  .insight-box.gap {{ border-top: 3px solid var(--basic); }}
  .insight-box h3 {{
    margin-top: 0;
    margin-bottom: 9px;
  }}
  .insight-box ul {{
    margin: 0;
    padding-left: 17px;
    color: var(--ink-2);
    font-size: 13.2px;
  }}
  .insight-box li {{
    margin-bottom: 9px;
  }}
  .insight-box li:last-child {{
    margin-bottom: 0;
  }}
  .habits-strip {{
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px dashed var(--border);
  }}
  .habits-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 8px;
  }}
  .habit-card {{
    background: #F8FAFC;
    border: 1px solid #DBEAFE;
    border-radius: 10px;
    padding: 11px 13px;
    font-size: 12.6px;
    color: var(--ink-2);
  }}
  .habit-card strong {{
    display: block;
    color: #1E40AF;
    font-size: 13px;
    margin-bottom: 3px;
  }}
  .tier-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 10px;
  }}
  .tier-card {{
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 12.8px;
  }}
  .tier-card strong {{
    display: block;
    margin-bottom: 4px;
    font-size: 13.2px;
  }}
  .tier-card.t-s {{ border-top: 3px solid var(--strong); }}
  .tier-card.t-b {{ border-top: 3px solid #F59E0B; }}
  .tier-card.t-f {{ border-top: 3px solid var(--fail); }}
  footer {{
    margin-top: 16px;
    padding: 14px 4px 0;
    font-size: 12px;
    color: var(--muted);
    border-top: 1px solid var(--border);
    line-height: 1.65;
  }}
  @media (max-width: 680px) {{
    .page {{ padding: 20px 14px 40px; }}
    header.hero, section {{ padding: 20px 18px; }}
    .kpi-grid, .dim-notes-grid, .two-col, .tier-grid, .habits-grid {{ grid-template-columns: 1fr; }}
  }}
  @media print {{
    * {{
      -webkit-print-color-adjust: exact !important;
      print-color-adjust: exact !important;
    }}
    body {{ background: #FFFFFF; font-size: 13.2px; line-height: 1.58; }}
    .page {{ max-width: 100%; padding: 0; }}
    header.hero, section {{
      border: 1px solid #D4D4D8;
      box-shadow: none;
      break-inside: avoid;
      page-break-inside: avoid;
      margin-bottom: 12px;
      padding: 16px 20px;
    }}
    h1 {{ font-size: 22px; }}
    h2 {{ font-size: 16px; margin-bottom: 8px; }}
    .kpi {{ padding: 8px 11px; }}
    .kpi-val {{ font-size: 17.5px; }}
    .dim-notes-grid {{ gap: 8px; margin-top: 10px; }}
    .dim-note-card {{ padding: 8px 11px; }}
    footer {{ break-inside: avoid; page-break-inside: avoid; margin-top: 10px; }}
  }}
</style>
</head>
<body>
<div class="page">

  <header class="hero">
    <div class="eyebrow">else human bench · Personal AI Collaboration Profile (V1)</div>
    <h1>{html.escape(title)}</h1>
    <p class="subtitle">
      {sampling_design_label(rep)}。{hero_subtitle_html}
    </p>
    <div class="hero-score-row">
      <div class="big-score-box">
        <div class="big-score">{score_label}</div>
        <div class="big-score-cap">{grad_note}</div>
      </div>
      {scale_html}
    </div>
    <div class="callout">
      {callout_html}
    </div>
  </header>

  <section>
    <h2><span class="sec-num">01</span>这套评测到底在测什么？（30 秒看懂）</h2>
    <p>
      很多评测测的是“模型有多强”或“一个人写了多少代码、花了多少 Token”。<strong>else human bench 只测一件事：在真实的日常协作里，人在关键节点上怎么驾驭 AI。</strong>编程、写文章、排版、做调研、做产品决策用完全同一把尺子。
    </p>
    <div class="tier-grid">
      <div class="tier-card t-s">
        <strong>高阶扎实 · 1.0 分（本次 {_fmt_int(comp['total_strong'])} 次）</strong>
        主动立清验收标准与红线、给决定性排错线索、亲自实测或设条件放权、主动沉淀和迭代方法。
      </div>
      <div class="tier-card t-b">
        <strong>基础及格 · 0.5 分（本次 {_fmt_int(comp['total_basic'])} 次）</strong>
        正常把事说清、没犯低级错误、能顺畅协作，但仅止于常规操作（把“及格”锚定在 50 分，打破“没犯错就满分”的水分）。
      </div>
      <div class="tier-card t-f">
        <strong>明显失职 · 0.0 分（本次 {_fmt_int(comp['total_fail'])} 次）</strong>
        高风险操作未设红线导致返工、未做验证盲目推送/定稿、无标准甩锅、或新会话零上下文硬接。
      </div>
    </div>
    <p style="margin-top:11px;margin-bottom:0;font-size:13px;color:#52525B;">
      <strong>关键去水分机制：</strong>强模型自己跑通测试全绿、自己发现看错表并改对、或自己顺手记项目笔记——这些功劳属于模型，不属于人。本次评测共自动拦下并隔离了 <strong>{_fmt_int(cov['excluded_model_only_checks'])} 次纯模型单方行为</strong>，既不给真人白送分，也不冤枉扣分。
    </p>
  </section>

  <section>
    <h2><span class="sec-num">02</span>全年使用背景（仅作底色，不直接换算成能力分）</h2>
    <p>Token 金额和用量反映协作背景。综合分对有来源覆盖的维度按有效样本进度折算。五维有效样本量各满 8 且累计实测满 50 题时，达到毕业口径。</p>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-val">{_fmt_int(m1.get('活跃天数'))} 天</div>
        <div class="kpi-lbl">活跃天数（{html.escape(str(date_span[0]))} – {html.escape(str(date_span[1]))}）</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">{_fmt_int(m1.get('与助手的会话数', cov['sessions_evaluated']))} 场</div>
        <div class="kpi-lbl">有效会话 · {_fmt_int(m1.get('人类发言轮数', cov['total_turns']))} 轮真人发言</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">{_fmt_tokens(m1.get('已记录的总 Token'))}</div>
        <div class="kpi-lbl">原生 Token · API 公开价等值{cost_str}</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">{m2.get('完整运行的每条真人输入平均步数', '—')} 步</div>
        <div class="kpi-lbl">每条指令平均驱动工具步数（最高 {_fmt_int(m2.get('完整运行的最多步数'))} 步）</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">{m4.get('人类交错推进的会话占比（%）', '—')}%</div>
        <div class="kpi-lbl">会话存在多线交错推进（并行时典型同时 {m4.get('并行时通常同时执行的会话数', '—')} 场）</div>
      </div>
      <div class="kpi">
        <div class="kpi-val">{_fmt_int(m5.get('后来被其他会话读取或调用的独立材料数'))} 份</div>
        <div class="kpi-lbl">跨会话被再次复用的脚本/规范/资产（共维护 {_fmt_int(m5.get('维护的独立材料数'))} 份）</div>
      </div>
    </div>
  </section>

  <section>
    <h2><span class="sec-num">03</span>五维能力画像</h2>
    {_svg_dimensions_chart(dims)}
    <div class="dim-notes-grid">
      {''.join(dim_notes_html)}
    </div>
  </section>

  <section>
    <h2><span class="sec-num">04</span>12 道细分考题拆解：招牌强项 vs 真实短板</h2>
    <div class="legend">
      <span><i class="dot" style="background:var(--strong)"></i>高阶 (1.0)</span>
      <span><i class="dot" style="background:#F59E0B"></i>及格 (0.5)</span>
      <span><i class="dot" style="background:var(--fail)"></i>失败 (0.0)</span>
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:66px;">编号</th>
          <th>能力考察项</th>
          <th class="num" style="width:74px;">得分</th>
          <th style="width:138px;">三档占比</th>
          <th class="num" style="width:108px;">高 / 及 / 败</th>
        </tr>
      </thead>
      <tbody>
        {''.join(check_rows_html)}
      </tbody>
    </table>
  </section>

  <section>
    <h2><span class="sec-num">05</span>深度解读：核心优势 × 最值钱的提分杠杆</h2>
    <div class="two-col">
      <div class="insight-box strength">
        <h3>当前最突出的优势项</h3>
        <ul>
          {''.join(strength_items_html)}
        </ul>
      </div>
      <div class="insight-box gap">
        <h3>最值得优先补齐的短板项</h3>
        <ul>
          {''.join(gap_items_html)}
        </ul>
      </div>
    </div>
    <div class="habits-strip">
      <h3 style="margin-top:0;">成本最低的高杠杆提分动作</h3>
      <div class="habits-grid">
        {''.join(habit_cards_html)}
      </div>
    </div>
  </section>

  <section>
    <h2><span class="sec-num">06</span>尺子公平性检验与阶段成长曲线</h2>
    <h3>跨客户端一致性</h3>
    <p>
      各客户端的评估题数与实测分布如下。
    </p>
    {_svg_client_fairness(clients)}

    <h3 style="margin-top:20px;">阶段成长轨迹（{html.escape(month_span_title)}）</h3>
    <p>{growth_text}</p>
    {_svg_monthly_chart(months)}
  </section>

  <footer>
    <strong>方法与覆盖说明：</strong>本报告由 <code>else human bench</code> 本地离线解析（L1/M v3）与结构化语义评审（L2/L3/计分 v{rep['scoring_version']}，评判模型 <code>{html.escape(rep['judge_model'])}</code>{exec_mode_str}{f"，探针校准：<code>{html.escape(str(routing_info.get('calibration_status')))}</code>" if routing_info.get('calibration_status') else ""}）生成。
    本次评估 {cov['sessions_evaluated']} 场会话中，{cov['scorable_turns']:,} 轮正文完整可读；另有 {cov['unscorable_evidence_gap_turns']:,} 轮因客户端本地仅存索引无正文（<code>metadata_only</code>），已单独隔离为覆盖缺口、不进分母也不扣分；{cov['excluded_model_only_checks']:,} 次纯模型单方动作已隔离不计分。
    当前为 V1 个人体检版，待多用户样本校准完成后开放 V2 跨人横比（跨模型裁判偏移将基于探针与聚合计数统一校准）。
  </footer>

</div>
</body>
</html>
"""


def _export_pdf_chromium(html_path: Path, pdf_path: Path) -> bool:
    browsers = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        shutil.which("chromium") or "",
        shutil.which("google-chrome") or "",
    ]
    browser = next((b for b in browsers if b and Path(b).is_file()), None)
    if not browser:
        return False
    with tempfile.TemporaryDirectory(prefix="ehb_pdf_profile_") as tmpdir:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={tmpdir}",
            f"--print-to-pdf={pdf_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        except subprocess.TimeoutExpired:
            return False
    return proc.returncode == 0 and pdf_path.is_file() and pdf_path.stat().st_size > 1000


def _export_pdf_macos_webkit(html_path: Path, pdf_path: Path) -> bool:
    if platform.system() != "Darwin":
        return False
    swift = shutil.which("swift")
    if not swift:
        return False
    with tempfile.NamedTemporaryFile("w", suffix=".swift", delete=False, encoding="utf-8") as fh:
        fh.write(_SWIFT_HTML_TO_PDF)
        swift_script = Path(fh.name)
    try:
        proc = subprocess.run(
            [swift, str(swift_script), str(html_path.resolve()), str(pdf_path.resolve())],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    finally:
        swift_script.unlink(missing_ok=True)
    return proc.returncode == 0 and pdf_path.is_file() and pdf_path.stat().st_size > 1000


def _export_pdf(html_path: Path, pdf_path: Path) -> bool:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if _export_pdf_chromium(html_path, pdf_path):
        return True
    return _export_pdf_macos_webkit(html_path, pdf_path)


def main(argv: list[str] | None = None) -> int:
    parser = RedactingArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True, help="Directory with score_report.json, l2/l3 jsonl")
    parser.add_argument("--snapshot", type=Path, help="Corresponding L1 snapshot dir for M1-M5 backdrop & timestamps")
    parser.add_argument("--html-out", type=Path, help="Output HTML path")
    parser.add_argument("--pdf-out", type=Path, help="Optional output PDF path")
    parser.add_argument("--title", default="2026 年度 AI 协作能力报告")
    args = parser.parse_args(argv)

    data = _compute_breakdowns(args.eval_dir, args.snapshot)
    html_out = args.html_out or (args.eval_dir / "else-human-bench-2026-report.html")
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(render_html(data, title=args.title), encoding="utf-8")
    print(redact_text(f"HTML → {html_out}"))

    if args.pdf_out:
        ok = _export_pdf(html_out, args.pdf_out)
        if ok:
            print(redact_text(f"PDF  → {args.pdf_out} ({args.pdf_out.stat().st_size:,} bytes)"))
        else:
            print("PDF export skipped (no compatible renderer succeeded); open HTML in Safari/Chrome and Print → Save as PDF.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
