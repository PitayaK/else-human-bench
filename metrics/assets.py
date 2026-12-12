"""M5. Only explicit human references and timestamped, successful file/tool events."""
import re
from collections import Counter, defaultdict
from pathlib import PurePosixPath

from .evidence import material_events, session_key, tool_history_complete
from .facts import instant, normalize_path, outcome, ratio

ASSET_NAMES = {"skill.md", "readme.md", "status.md", "progress.md", "memory.md", "agents.md",
               "claude.md", "handoff.md", "handover.md", "交接.md", "交接摘要.md"}
ASSET_DIRS = {"memory", "memories", "templates", "skills"}
SCRIPT_EXT = {".py", ".js", ".mjs", ".cjs", ".ts", ".sh", ".bash", ".zsh", ".rb", ".pl", ".ps1"}
UNIX_SCRIPTS = {"scripts", "bin"}
SCAFFOLD = re.compile(r"(?:^|[;&|]\s*)(?:(?:npm|pnpm|yarn|bun)\s+create\b|(?:npx|bunx)\s+create-[\w-]+|(?:cargo|uv|rails)\s+(?:new|init)\b|cookiecutter\s+|create-next-app\s+|create-vite\s+)")
SLASH = re.compile(r"^/([a-zA-Z][\w:-]*)(?=\s|$)", re.ASCII)
SKILL_TAG = re.compile(r"\[\$([\w.:-]+)\]\(([^)\n]*/SKILL\.md|skill://[^)\n]+)\)", re.I)
TEXT_SKILL = re.compile(r"^(?:\$([\w.:-]+)(?=\s|$)|(?:请)?(?:使用|调用|运行)\s*\$([\w.:-]+))")
ADMIN_SLASH = {"clear", "compact", "context", "cost", "exit", "help", "init", "login", "logout", "model",
               "permissions", "quit", "rename", "resume", "status", "usage"}
FORCED = re.compile(
    r"(?:上个|上次|之前|前一|刚才|上一|原来).{0,48}(?:限流|额度用完|达到.{0,8}(?:限额|上限)|rate limit|usage limit)"
    r"|(?:限流|额度用完|rate.limit(?:ed)?|usage limit).{0,70}(?:续跑|继续|接着|resume|continue|pick up)"
    r"|(?:previous|last|earlier)\s+(?:session|chat|conversation).{0,80}(?:rate.limit|quota|usage limit)",
    re.I | re.S,
)
TITLE_CUE = re.compile(r"(?:会话|对话|聊天|session|conversation|chat)\s*(?:名为|名称为|叫作|叫|named|titled|[：:])?\s*$", re.I)


def temporary_file(path):
    path = path.replace("\\", "/")
    return (path.startswith(("/tmp/", "/private/tmp/", "/var/tmp/", "/private/var/tmp/",
                             "/var/folders/", "/private/var/folders/"))
            or "/appdata/local/temp/" in path.casefold()
            or bool(re.match(r"^[a-z]:/windows/temp/", path, re.I)))


def persistent_script(path):
    p = PurePosixPath(path)
    if {"node_modules", ".venv", "site-packages", ".git", "__pycache__"} & set(p.parts):
        return False
    if temporary_file(path):
        return False
    return p.suffix.lower() in SCRIPT_EXT or (not p.suffix and "bin" in p.parts)


_SECRET_EXT = {".key", ".pem", ".p12", ".secret", ".token"}
_SLUG_ONLY = re.compile(r"^[a-z0-9][a-z0-9_.-]*$", re.I)
_TITLE_FALSE_BEFORE = re.compile(r"(?:添加了|安装了|下载了|发[：:]|发送[：:]?)\s*$")
_TITLE_FALSE_AFTER = re.compile(r"^\s*(?:技能|skill|命令|工具|指令|这个指令)", re.I)
_LEGACY_REQUEST_SPLIT = re.compile(r"(?m)^## My request(?: for Codex)?:[ \t]*\r?\n?")


def _claude_auto_memory(parts):
    return ".claude" in parts and "projects" in parts and "memory" in parts


def _non_quoted_lines(text):
    for _, line in indexed_unquoted_lines(text):
        yield line


def indexed_unquoted_lines(text):
    fence = None
    for position, line in enumerate((text or "").splitlines(), 1):
        stripped = line.lstrip()
        if fence:
            if stripped.startswith(fence) and set(stripped.rstrip()) == {fence[0]}:
                fence = None
            continue
        marker = re.match(r"^`{3,}|^~{3,}", stripped)
        if marker:
            fence = marker.group()
            continue
        if stripped.startswith(">"):
            continue
        yield position, stripped


def is_asset(path):
    if temporary_file(path):
        return False
    p = PurePosixPath(path.replace("\\", "/").lower())
    if p.name in {".key", ".env"} or p.name.startswith(".env.") or p.suffix in _SECRET_EXT:
        return False
    dirs = set(p.parts[:-1])
    if _claude_auto_memory(dirs):
        return False
    return (p.name in ASSET_NAMES or bool(dirs & ASSET_DIRS)
            or (bool(dirs & UNIX_SCRIPTS) and persistent_script(path)))


def skill_at_path(path):
    p = PurePosixPath(path.replace("\\", "/"))
    parts = p.parts
    if p.name.lower() != "skill.md" or "skills" not in parts or ".system" in parts or temporary_file(path):
        return None
    return p.parent.name


def declared_skills(turn):
    # Mentions in quoted examples or arbitrary prose are not invocations. Only
    # client-rendered skill tags (outside code/quotes) or a leading explicit command qualify.
    raw = turn.get("user_text") or ""
    if match := _LEGACY_REQUEST_SPLIT.search(raw):
        body = raw[match.end():]
    else:
        body = raw
    text = body.lstrip()
    found = {entry["name"]: entry.get("path") for entry in turn.get("user_skill_invocations", [])
             if entry.get("name") and entry.get("source") != "builtin"}
    for line in _non_quoted_lines(body):
        for tag in SKILL_TAG.finditer(line):
            if not found.get(tag[1]):
                found[tag[1]] = None if tag[2].lower().startswith("skill://") else tag[2]
    while (tag := SKILL_TAG.match(text)) is not None:
        text = text[tag.end():].lstrip(" ,，、\t\n")
    explicit = TEXT_SKILL.match(text)
    if explicit:
        found.setdefault(explicit[1] or explicit[2], None)
    slash = SLASH.match(text)
    command = (slash[1] if slash and slash[1].lower() not in ADMIN_SLASH
               and not turn.get("builtin_slash_command") else None)
    return found, command


def prior_references(turn, prior):
    raw = turn.get("user_text") or ""
    lower = raw.casefold()
    reasons = set()
    for earlier in prior:
        sid = earlier["session_id"]
        if len(sid) >= 8 and sid.casefold() in lower:
            escaped = re.escape(sid)
            if re.search(r"(?<![\w/\\.-])" + escaped + r"(?![\w/\\-]|\.(?!\s|$))", raw, re.I | re.ASCII):
                reasons.add("prior_session_id")
        title = (earlier.get("title") or "").strip()
        if len(title) < 4 or title.casefold() not in lower:
            continue
        # Titles are frequently generated from the first prompt. A standalone
        # quoted title (not a bare skill slug or quoted example) or an explicit
        # "会话 <title>" cue gives it referential force.
        for match in re.finditer(re.escape(title), raw, re.I):
            start, end = match.span()
            has_cue = bool(TITLE_CUE.search(raw[max(0, start-30):start]))
            quoted = (start and end < len(raw) and raw[start-1] in "「『“《\"'"
                      and raw[end] in "」』”》\"'")
            if has_cue:
                reasons.add("prior_session_title")
                break
            if quoted and not _SLUG_ONLY.fullmatch(title):
                before_quote = raw[max(0, start-20):start-1]
                after_quote = raw[end+1:end+20]
                if not _TITLE_FALSE_BEFORE.search(before_quote) and not _TITLE_FALSE_AFTER.search(after_quote):
                    reasons.add("prior_session_title")
                    break
    return reasons


# Human-facing commands and explicit file references only. Free-text intent is for L2.
REQUEST_PATH = re.compile(
    r"(?:请)?(?:使用|调用|执行|沿用|按照|参考|接续|接着|继续|读取)|\b(?:use|invoke|run|reuse|resume|continue|read)\s+",
    re.I)
PATH_TOKEN = re.compile(r"\[[^\]\n]*\]\(([^)\n]+)\)|`([^`\n]+)`|([^\s，。；,;\n]+\.[A-Za-z0-9_-]+)")
HANDOFF_FILES = {"handoff.md", "handover.md", "progress.md", "status.md", "交接.md", "交接摘要.md"}
METHOD_ASSETS = {"skill", "template", "script", "command"}
ASSET_KINDS = METHOD_ASSETS | {"memory", "rules", "guidelines", "handoff", "progress", "spec"}


def _requests(turn, session, home):
    """Objects explicitly specified in a structured reference or a direct path instruction."""
    explicit = {}
    for item in turn.get("material_requests", []):
        if item.get("id"):
            if item.get("kind") == "file":
                path = normalize_path(str(item["id"]), session.get("workspace_path"), home)
                if not path or temporary_file(path):
                    continue
                key = ("file", path)
            else:
                scope = str(item.get("scope") or session["client"])
                key = ("object", scope, str(item["id"]))
            explicit[key] = str(item.get("asset_kind") or "")
    text = turn.get("user_text") or ""
    fence = None
    for line in text.splitlines():
        line = line.lstrip()
        if fence:
            if line.startswith(fence) and set(line.rstrip()) == {fence[0]}:
                fence = None
            continue
        marker = re.match(r"^`{3,}|^~{3,}", line)
        if marker:
            fence = marker.group()
            continue
        if line.startswith(">"):
            continue
        # Only match adjacent instruction/object pairs; a distant verb does not
        # establish adoption of every filename in a pasted document.
        match = REQUEST_PATH.match(line)
        if not match:
            continue
        target = PATH_TOKEN.match(line[match.end():].lstrip())
        if target:
            path = normalize_path(next(v for v in target.groups() if v is not None),
                                  session.get("workspace_path"), home)
            if path and (is_asset(path) or persistent_script(path)):
                explicit[("file",path)] = ""
    return explicit


def _asset_kind(obj):
    if obj.kind == "file" and temporary_file(obj.label):
        return None
    if obj.asset_kind in ASSET_KINDS:
        return obj.asset_kind
    if obj.kind != "file" or not is_asset(obj.label):
        return None
    path = PurePosixPath(obj.label)
    if skill_at_path(obj.label):
        return "skill"
    if "templates" in (p.lower() for p in path.parts[:-1]):
        return "template"
    if persistent_script(obj.label):
        return "script"
    return "material"


def _method_key(obj):
    if skill_at_path(obj.label) and obj.kind == "file":
        return "skill", obj.key
    kind = _asset_kind(obj)
    if kind in METHOD_ASSETS:
        return kind, obj.key
    if obj.kind == "file" and persistent_script(obj.label):
        return "script", obj.key
    return None


def _human_text_complete(s):
    # An absent text field on a metadata-only source is not a negative.
    return s.get("text_observed") is not False and all(
        t.get("text_observed") is not False and
        (bool(t.get("user_text")) or t.get("image_count", 0) or t.get("attached_files"))
        for t in s["turns"])


def _followup(sessions, writes, reads):
    observed_dates = [instant(t["timestamp"]) for s in sessions for t in s["turns"] if t.get("timestamp")]
    observed_dates.extend(instant(t["ended_at"]) for s in sessions for t in s["turns"] if t.get("ended_at"))
    cutoff = max(observed_dates, default=None)
    start = min(observed_dates, default=None)
    session_dates = [(session_key(s), s.get("workspace_path"), instant(s["started_at"]),
                      all(tool_history_complete(t) for t in s["turns"])) for s in sessions]
    conversions, unknown, no_later_read = [], 0, 0
    details = []
    for obj, episodes in sorted(writes.items()):
        confirmed = [(time, sid, ws) for sid, ws, time in episodes if time is not None]
        result = {"object": list(obj), "writing_sessions": len({sid for sid,_,_ in episodes}),
                  "status": "insufficient_followup"}
        if confirmed:
            first, first_owner, workspace = min(confirmed)
            result["first_observed_write_at"] = first.isoformat()
            result["followup_seconds"] = (cutoff-first).total_seconds() if cutoff and cutoff >= first else None
            # One later observed read matches this object once. The other session
            # may have been opened before the writing session.
            match = None
            for read_time, reader in sorted(reads.get(obj, ())):
                previous = [(w, sid) for w, sid, _ in confirmed if sid != reader and w < read_time]
                if previous:
                    write_time, writer = max(previous)
                    match = {"object": list(obj), "path": obj[-1], "writing_session": list(writer),
                             "reading_session": list(reader), "written_at": write_time.isoformat(),
                             "read_at": read_time.isoformat()}
                    break
            if match:
                conversions.append(match)
                result["status"] = "later_read_or_invocation_observed"
            else:
                # With no agreed follow-up horizon, describe ONLY observed
                # follow-up within this workspace/window. Other histories stay unknown.
                after = [complete for sid, ws, stamp, complete in session_dates
                         if workspace and ws == workspace and sid != first_owner and stamp and stamp > first]
                result["followup_sessions"] = len(after)
                result["complete_followup_sessions"] = sum(after)
                if after and all(after):
                    result["status"] = "no_read_observed_in_visible_followup"
                    no_later_read += 1
        unknown += result["status"] == "insufficient_followup"
        details.append(result)
    return {"unique_paths": len(writes), "unique_reused_paths": len(conversions),
            "insufficient_followup": unknown, "no_read_in_visible_followup": no_later_read,
            "observed_from": start.isoformat() if start else None, "observed_until": cutoff.isoformat() if cutoff else None,
            "evidence": conversions, "objects": details,
            "followup_rule": "首次已知写入后，实测另一独立会话读取或调用即可确认。未发现读取时，只有同一工作区存在后来独立会话且其工具历史均完整才记为该段可见历史里未观测到读取。其余单列；没有假定统一随访天数。"}


def assets(sessions, home):
    writes, reads = defaultdict(list), defaultdict(set)
    methods = defaultdict(lambda: {"requested": set(), "receipts": set(), "by_initiator": defaultdict(set)})
    labels = {}
    matched_request_sessions = set()
    write_operations = scaffold_operations = 0
    maintenance_sessions = set()
    raw_sources = Counter()
    forced_sessions, handoffs, text_known, fully_observed = set(), {}, set(), set()
    prior = []
    for session in sessions:
        sid = session_key(session)
        source_home = session.get("source_home") or home
        workspace = session.get("workspace_path")
        turns = session["turns"]
        readable = _human_text_complete(session)
        if readable:
            text_known.add(sid)
        if all(tool_history_complete(t) for t in turns):
            fully_observed.add(sid)
        forced = (session.get("forced_rate_limit_resume") or session.get("is_rate_limit_continuation")
                  or any(FORCED.search(t.get("user_text") or "") for t in turns[:2]))
        if forced:
            forced_sessions.add(sid)
        reasons = set()
        work = turns
        if session.get("unassigned_steps"):
            work = [*turns, {"steps":session["unassigned_steps"]}]
        for turn_pos, turn in enumerate(work):
            requests = _requests(turn, session, source_home)
            declared, slash = declared_skills(turn)
            skill_paths = {}
            for name, raw_path in declared.items():
                path = normalize_path(raw_path, workspace, source_home)
                if path and not temporary_file(path):
                    skill_paths[name] = ("file", path)
            for activation in turn.get("user_skill_invocations", []):
                name = activation.get("name")
                if activation.get("source") == "builtin" or not name:
                    continue
                raw_sources[str(activation.get("source") or "unspecified")] += 1
            targets = defaultdict(set)
            receipts = []
            for step in turn["steps"]:
                if step.get("is_system_injected") or outcome(step) != "success":
                    continue
                scaffold = step.get("is_scaffold") or SCAFFOLD.search(step.get("command") or "")
                for obj in material_events(step, "write", session, source_home):
                    if not _asset_kind(obj):
                        continue
                    if scaffold:
                        scaffold_operations += 1
                        continue
                    write_operations += 1
                    maintenance_sessions.add(sid)
                    # A completed write with no exact completion time is still a
                    # maintenance event. Its order relative to other sessions is unknown.
                    writes[obj.key].append((sid, workspace, instant(step.get("ended_at"))))
                named_skill = step.get("skill_invoked") if step.get("skill_source") != "builtin" else None
                matched_skill = False
                for action in ("read","invoked"):
                    for obj in material_events(step, action, session, source_home):
                        if (obj.kind == "file" and PurePosixPath(obj.label.replace("\\", "/")).name.lower()
                                in {"agents.md", "claude.md"} and obj.key not in requests):
                            continue
                        when = instant(step.get("timestamp"))
                        if when:
                            reads[obj.key].add((when, sid))
                        key = _method_key(obj)
                        if not key or (key[0] in {"script","command"} and action != "invoked"):
                            continue
                        name = (skill_at_path(obj.label) if key[0]=="skill" else None) or obj.label
                        if key[0] == "skill":
                            if step.get("skill_source") == "builtin":
                                continue
                            targets[name].add(obj.key)
                            matched_skill |= name == named_skill
                        labels[key] = name
                        receipts.append((key, step.get("initiator")))
                if named_skill and not matched_skill:
                    receipts.append((("skill", str(named_skill)), step.get("initiator")))
            def skill_key(name, for_request=False):
                if name in skill_paths and (for_request or not targets[name]):
                    obj = skill_paths[name]
                elif len(targets[name]) == 1:
                    obj = next(iter(targets[name]))
                else:
                    obj = ("named", session["client"], workspace or "", name)
                return ("skill", obj)
            requested = {skill_key(name, for_request=True) for name in declared}
            for key in requested:
                labels.setdefault(key, key[1][-1] if key[1][0]=="named" else skill_at_path(key[1][-1]) or key[1][-1])
            for obj, kind in requests.items():
                if obj[0] == "file":
                    path = obj[-1]
                    if not kind:
                        if skill_at_path(path):
                            kind = "skill"
                        elif "templates" in PurePosixPath(path).parts:
                            kind = "template"
                        elif persistent_script(path):
                            kind = "script"
                    if turn_pos < 2 and PurePosixPath(path).name.lower() in HANDOFF_FILES:
                        reasons.add("human_specified_handoff_document")
                if turn_pos < 2 and kind == "handoff":
                    reasons.add("human_specified_handoff_document")
                if kind in METHOD_ASSETS:
                    key = kind, obj
                    requested.add(key)
                    labels.setdefault(key, obj[-1])
            if slash and slash not in declared:
                key = ("command", ("named", session["client"], workspace or "", slash))
                requested.add(key)
                labels[key] = slash
            for key in requested:
                methods[key]["requested"].add(sid)
            for key, initiator in receipts:
                if isinstance(key[1], str):
                    name = key[1]
                    key = skill_key(name)
                    labels.setdefault(key, name)
                origin = "human" if key in requested or initiator == "human" else (
                    "agent" if initiator == "agent" else "unknown")
                if key in requested:
                    matched_request_sessions.add(sid)
                methods[key]["receipts"].add(sid)
                methods[key]["by_initiator"][origin].add(sid)
            if not forced and turn_pos < 2 and turn.get("user_text"):
                earlier = [s for s in prior if instant(s["started_at"]) < instant(session["started_at"])]
                reasons.update(prior_references(turn, earlier))
        if reasons and not forced:
            handoffs[sid] = {reason:1 for reason in sorted(reasons)}
        prior.append(session)
    request_sessions, receipt_sessions = set(), set()
    actual_skill_sessions = set()
    by_initiator = {"human": set(), "agent": set(), "unknown": set()}
    rank = []
    for key, facts in methods.items():
        requested, received = facts["requested"], facts["receipts"]
        request_sessions.update(requested)
        receipt_sessions.update(received)
        if key[0] == "skill":
            actual_skill_sessions.update(received)
        for name, group in by_initiator.items():
            group.update(facts["by_initiator"][name])
        rank.append({"kind":key[0], "name":labels[key], "object":list(key[1]),
                     "sessions":len(received), "human_request_sessions":len(requested),
                     "repeated_across_sessions": len(received)>=2,
                     "receipt_sessions_by_initiator":{name:len(facts["by_initiator"][name])
                                                      for name in ("human","agent","unknown")}})
    rank.sort(key=lambda row:(-row["sessions"], -row["human_request_sessions"], row["kind"], row["object"]))
    method_known = fully_observed | receipt_sessions
    handoff_known = (text_known | set(handoffs)) - forced_sessions
    return {"asset_maintenance_count": {"file_write_operations":write_operations, "sessions":len(maintenance_sessions),
                                        "unique_paths":len(writes), "scaffold_operations_excluded":scaffold_operations},
            "skill_and_script_reuse": {"sessions":len(receipt_sessions),
                                       "sessions_without_observed_call":len(fully_observed - receipt_sessions),
                                       "unknown_sessions":len(sessions)-len(method_known),
                                       "top":rank,
                                       "human_request_sessions":len(request_sessions),
                                       "human_requested_and_observed_sessions":len(matched_request_sessions),
                                       "receipt_sessions_by_initiator":{name:len(group) for name,group in by_initiator.items()},
                                       "repeated_methods":sum(row["repeated_across_sessions"] for row in rank),
                                       "structured_activation_sources":dict(sorted(raw_sources.items())),
                                       "skill_only_sessions":len(actual_skill_sessions)},
            "cross_session_handoff_ratio": {"sessions":len(handoffs), "denominator":len(handoff_known),
                                            "ratio":ratio(len(handoffs),len(handoff_known)),
                                            "by_session":{"/".join(k):v for k,v in handoffs.items()},
                                            "forced_rate_limit_resumes_excluded":len(forced_sessions),
                                            "unknown_sessions":len(sessions)-len(forced_sessions)-len(handoff_known)},
            "codify_to_reuse_conversion":_followup(sessions, writes, reads),
            "method":"按独立材料及独立会话统计。明确指定和实际读取/执行的回执分开。自动注入排除。仅在有发起证据时区分人或 Agent 的选择。接续需可核对的真人明确引用，普通读取和限流续跑另处置。"}
