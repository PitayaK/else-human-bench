"""M2–M4, calculated from timestamped canonical events without reading source files."""
import math
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import PurePosixPath
from statistics import median

from .evidence import (execution_intervals, is_execution, material_events, merged, session_key,
                       session_steps, step_interval, tool_history_complete)
from .facts import instant, normalize_path, outcome, ratio


DOMAIN_EXTENSIONS = {
    "backend_code": ".py .pyi .go .sql .java .kt .kts .c .cpp .cc .h .hpp .rs .rb .php .scala .cs .swift .js .ts .mjs .cjs .mts .cts .proto",
    "frontend_ui": ".tsx .jsx .css .scss .sass .less .html .htm .vue .svelte .astro .styl",
    "docs_content": ".md .mdx .markdown .txt .rst .org .adoc .doc .docx .odt .ppt .pptx .key .pdf .tex .srt .vtt",
    "config_scripts": ".json .jsonc .json5 .yaml .yml .toml .ini .cfg .conf .sh .bash .zsh .fish .ps1 .bat .cmd .lock .xml .properties .plist .rc",
    "data_tables": ".csv .tsv .xlsx .xls .ods .parquet .arrow .feather .db .sqlite .jsonl .ndjson",
    "media_design": ".png .jpg .jpeg .gif .webp .heic .tiff .svg .ico .bmp .avif .mp4 .mov .mkv .webm .wav .mp3 .m4a .ogg .flac .ai .psd .fig .sketch .indd .ttf .otf .woff .woff2",
}
EXTENSION_DOMAIN = {ext: name for name, exts in DOMAIN_EXTENSIONS.items() for ext in exts.split()}


def domain(path):
    p = PurePosixPath(path.lower())
    if (p.name.startswith((".env", "dockerfile", "makefile", "containerfile", "tsconfig"))
            or p.name in {".gitignore", ".dockerignore", ".editorconfig", ".npmrc", ".gitattributes", "procfile"}):
        return "config_scripts"
    if p.suffix in {".ts", ".js", ".mjs"}:
        if p.name.startswith(("route.", "middleware.")) or "api" in p.parts:
            return "backend_code"
        if set(p.parts) & {"components", "frontend", "ui", "views", "hooks", "pages"}:
            return "frontend_ui"
    return EXTENSION_DOMAIN.get(p.suffix, "other")


def _interleaved(human_events):
    # Only actual human turns imply an attention switch. Simultaneous timestamps
    # do not have an inferable A/B ordering and cannot alone prove the pattern.
    last_seen = {}
    recent = []
    involved = set()
    for when, items in groupby(sorted(human_events), key=lambda pair: pair[0]):
        current = {session_id for _, session_id in items}
        recent = [(stamp, ids) for stamp, ids in recent if when - stamp <= 1800]
        for session_id in current:
            previous = last_seen.get(session_id)
            if previous is None or when - previous > 1800:
                continue
            others = {item for stamp, ids in recent if previous < stamp < when for item in ids if item != session_id}
            if others:
                involved.add(session_id)
                involved.update(others)
        recent.append((when, current))
        last_seen.update(dict.fromkeys(current, when))
    return involved


def distribution(values):
    ordered = sorted(values)
    return {"n": len(ordered), "median": median(ordered) if ordered else None,
            "p90": ordered[math.ceil(0.9 * len(ordered)) - 1] if ordered else None,
            "max": ordered[-1] if ordered else None}


def leverage(sessions):
    records = []
    controls = partial_count = 0
    for s in sessions:
        for index, turn in enumerate(s["turns"], 1):
            steps = [step for step in turn["steps"] if is_execution(step)]
            controls += len(turn["steps"]) - len(steps)
            if not steps:
                continue
            known_count = tool_history_complete(turn)
            record = {"client": s["client"], "session_id": s["session_id"], "event_id": turn.get("event_id"),
                      "turn_index": turn.get("turn_index", index), "user_message_id": turn.get("user_message_id"),
                      "step_count": len(steps) if known_count else None,
                      "observed_step_count": len(steps)}
            partial_count += not known_count
            records.append(record)
    counts = [r for r in records if r["step_count"] is not None]
    largest = max(counts, key=lambda r:r["step_count"], default=None)
    steps = distribution([r["step_count"] for r in counts])
    return {
        "step_count": steps, "max_steps_turn": largest,
        "per_execution_turn": records,
        "coverage": {"observed_execution_turns": len(records), "step_count_lower_bounds": partial_count,
                     "control_or_injected_calls_excluded": controls},
        "tool_active_turns": len(records),
        "all_human_tool_active_turns": sum(bool(t["steps"]) for s in sessions for t in s["turns"]),
        "steps_per_turn_median": steps["median"], "steps_per_turn_p90": steps["p90"],
        "method": "执行类调用含失败尝试。单条输入的步数分布取有执行类调用且工具历史完整的轮次，历史不完整时记录已观测步数下限。",
    }


def breadth(sessions, home):
    workspaces = Counter()
    missing_workspace = unlocated = 0
    operations, per_session = Counter(), Counter()
    visible_write_sessions = 0
    for s in sessions:
        native = s.get("native_workspace_id")
        source_home = s.get("source_home") or home
        path = normalize_path(s.get("workspace_path"), None, source_home)
        if native:
            key = f"{s['client']}:{s.get('account_id') or ''}:{native}"
        elif (path and path not in ("/", normalize_path(source_home, None, source_home)) and
              not (len(path) == 3 and path.endswith(":/")) and
              not any(path == tmp or path.startswith(tmp + "/") for tmp in
                      ("/tmp", "/private/tmp", "/var/tmp", "/private/var/folders", "/var/folders"))):
            key = path
        else:
            key = None
        if key:
            workspaces[key] += 1
        else:
            missing_workspace += 1
        kinds = set()
        for step in session_steps(s):
            if outcome(step) != "success":
                continue
            materials = material_events(step, "write", s, source_home)
            unlocated += bool(step.get("is_write") and not materials)
            for obj in materials:
                if obj.kind == "file":
                    kind = domain(obj.label)
                else:
                    kind = {"document":"docs_content", "table":"data_tables", "spreadsheet":"data_tables",
                            "presentation":"docs_content", "image":"media_design"}.get(obj.kind, "other")
                operations[kind] += 1
                kinds.add(kind)
        per_session.update(kinds)
        visible_write_sessions += bool(kinds)
    total = sum(operations.values())
    repeated = {k:v for k,v in sorted(workspaces.items()) if v >= 3}
    domains = [*DOMAIN_EXTENSIONS, "other"]
    return {"workspaces_count": len(workspaces), "repeated_workspaces_count": len(repeated),
            "workspaces": dict(sorted(workspaces.items())), "sessions_without_workspace": missing_workspace,
            "active_workspaces_count": len(repeated), "active_workspaces": repeated,
            "material_session_counts": {k:per_session[k] for k in domains},
            "sessions_with_observed_writes": visible_write_sessions,
            "file_write_operations": total, "file_ops_domain_distribution": {
                k: {"count": operations[k], "ratio": ratio(operations[k], total)} for k in domains},
            "successful_write_steps_without_path": unlocated,
            "method": "按全部真人会话计算工作区，重复使用门槛为三场。材料覆盖按有成功写入的独立会话数，同场可涉及多类；写入操作另按每一步的独立对象计数。"}


def concurrency(sessions):
    events = []
    endings = Counter()
    buckets = defaultdict(set)
    interval_sessions = 0
    sortable, untimed = set(), 0
    for s in sessions:
        sid = session_key(s)
        spans = []
        for t in s["turns"]:
            stamp = instant(t.get("timestamp"))
            if stamp is not None:
                events.append((stamp.timestamp(), sid))
                sortable.add(sid)
            spans.extend(execution_intervals(t))
            for point in (stamp, instant(t.get("ended_at"))):
                if point is not None:
                    buckets[int(point.timestamp() // 600)].add(sid)
        for step in s.get("unassigned_steps", []):
            span = step_interval(step)
            if span is not None:
                spans.append(span)
        for step in session_steps(s):
            stamp = instant(step.get("timestamp"))
            for point in (stamp, instant(step.get("ended_at"))):
                if point is not None:
                    buckets[int(point.timestamp() // 600)].add(sid)
            untimed += stamp is None
        union = [(a,b) for a,b in merged(spans) if a < b]
        if union:
            interval_sessions += 1
            for start, end in union:
                endings[start] += 1
                endings[end] -= 1

    active = 0
    previous = None
    seconds_by_size = Counter()
    for point, delta in sorted(endings.items()):
        if previous is not None and active > 0:
            seconds_by_size[active] += point - previous
        previous = point
        active += delta
    parallel = sum(seconds for n,seconds in seconds_by_size.items() if n >= 2)
    total = sum(seconds_by_size.values())
    involved = _interleaved(events)
    bucket_sizes = [len(ids) for ids in buckets.values()]
    typical = None
    accumulated = 0
    for size, seconds in sorted(seconds_by_size.items()):
        if size >= 2:
            accumulated += seconds
            if accumulated >= parallel / 2:
                typical = size
                break
    return {"interleaved_session_count": len(involved), "sortable_sessions_count": len(sortable),
            "sessions_without_sortable_time": len(sessions)-len(sortable),
            "interleaved_session_ratio": ratio(len(involved),len(sortable)),
            "sessions_with_execution_intervals": interval_sessions,
            "sessions_without_execution_intervals": len(sessions)-interval_sessions,
            "observed_execution_seconds": round(total,6) if interval_sessions else None,
            "parallel_seconds": round(parallel,6) if interval_sessions else None,
            "parallel_time_ratio": ratio(parallel,total),
            "seconds_by_concurrent_session_count": {str(n):round(seconds,6) for n,seconds in sorted(seconds_by_size.items())},
            "peak_concurrent_agents": max(seconds_by_size, default=None), "typical_concurrent_agents": typical,
            "concurrent_10min_buckets": sum(n>=2 for n in bucket_sizes), "active_10min_buckets": len(buckets),
            "steps_without_timestamp": untimed,
            "method": "交错为30分钟内真人发言 A→B→A；同刻不推断先后。并行时长按独立会话内执行区间合并后求重叠。典型并发数以并行区间时长加权取中位数。10分钟同窗活动仅作明细。"}
