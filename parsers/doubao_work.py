"""Doubao Work desktop and Doubao App work-mode native evidence, read-only.

Protocol evidence and public fixtures:
https://github.com/alibaba/loongsuite-pilot/blob/3d9f44c08a2cb96d8a3878f1c6c69b24b30fb32c/docs/doubao-work.md
https://github.com/alibaba/loongsuite-pilot/tree/3d9f44c08a2cb96d8a3878f1c6c69b24b30fb32c/tests/unit/inputs
The shape under .sessions is product-specific. Product tasks, child trajectories,
ordinary Doubao chat, and Feishu group chat are independent sources.
"""
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ._transcript import add_text, count, parts, rows, utc
from .common import visible_payload, finish_step, make_step, make_turn


NAMESPACES = {".doubaowork": "doubao_work", ".doubao": "doubao_app_work"}
HEADER = re.compile(r"^## \[([^\]\r\n]+)\] 需求\s*$")
MAIN = re.compile(r"m_[A-Za-z0-9]+\Z")
LOG = re.compile(r"saman(?:_frontend)?_\d{4}\.\d{4}\.\d+\.log\Z")
LOCAL_RECEIPT = "local-file-local-tools-sse-wiring.ts (0)"
CLOCK = re.compile(r"^\[\d+:\d+:(\d{4})/(\d{6}\.\d{3,6}):(?:INFO|WARNING|ERROR):(?:FRONTEND|CONSOLE)\(0\)\]")
SKILL_LINK = re.compile(r"\[([^\]\r\n]+)\]\((?:<([^<>\r\n]+)>|([^\s()<>]+))\)")
START = {"on_message_session_start", "on_message_sending_start"}
LIFECYCLE = START | {"on_message_sending_end", "on_message_receiving_end", "on_message_session_end"}


def _claim(path, audit):
    audit.setdefault("claimed_paths", []).append(str(path))


def _layout(path):
    if path.name not in {"assignment.md", "trajectory.jsonl"} or len(path.parents) < 8:
        return None
    system, actor, agents, conversation, sessions, workspace, mode, namespace = path.parents[:8]
    if (system.name, agents.name, sessions.name, workspace.name, mode.name) != (
            "system", "agents", ".sessions", "workspace", "agent_mode"):
        return None
    if namespace.name not in NAMESPACES:
        return None
    return NAMESPACES[namespace.name], conversation, actor


def _clean(text):
    """The main trajectory can contain injected user-role reminders and completion notifications."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    while text.startswith("<system-reminder>"):
        head, sep, tail = text.partition("</system-reminder>")
        if not sep or "<system-reminder>" in head[len("<system-reminder>"):]:
            return ""
        text = tail.strip()
    if text.startswith(("<task-notification>", "<subagent_notification>", "<subagent-result>")):
        return ""
    return text


def _key(text):
    # The app expands a selected skill URI into its on-disk SKILL.md. Keep
    # the native input verbatim and compare only the observed target variants.
    def normalize(match):
        target = (match[2] or match[3]).replace(chr(92), "/")
        name = re.fullmatch(r"skill://([\w.-]+)(?:\?[^\s]*)?", target)
        if not name:
            name = re.fullmatch(r"(?:/|[A-Za-z]:/).*/\.doubao(?:work)?/agent_mode/workspace/\.skills/([\w.-]+)/SKILL\.md", target)
        return f"[{match[1]}](skill://{name[1]})" if name else match[0]
    return SKILL_LINK.sub(normalize, text)


def _wall_clock(raw, path):
    header = CLOCK.match(raw[:96].decode("ascii", "ignore"))
    if not header:
        return None
    try:
        return datetime.strptime(path.name.split("_")[-1][:4] + header[1] + header[2], "%Y%m%d%H%M%S.%f")
    except ValueError:
        return None


def _demands(file, audit):
    if not file.is_file() or file.is_symlink():
        return []
    _claim(file, audit)
    demands = []
    date, body, fence = None, [], None

    def flush():
        text = _clean("".join(body))
        if date is not None and text:
            demands.append((utc(date), text))
        elif date is not None:
            count(audit, "empty_or_injected_demands")

    try:
        with file.open(encoding="utf-8-sig") as source:
            for line in source:
                delim = re.match(r"^\s*(`{3,}|~{3,})", line)
                if delim:
                    if fence is None:
                        fence = delim[1]
                    elif line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                        fence = None
                match = HEADER.fullmatch(line.rstrip("\r\n")) if fence is None else None
                if match:
                    flush()
                    date, body = match[1], []
                elif date is not None:
                    body.append(line)
            flush()
    except (OSError, UnicodeError) as exc:
        audit.setdefault("unreadable_files", []).append({"path": str(file), "reason": type(exc).__name__})
    return demands


def _sdk_events(root, audit):
    """Keep only lifecycle metadata and observed local callback states; never decode business file bodies."""
    requests, mappings = {}, defaultdict(set)
    starts, results = defaultdict(set), defaultdict(set)
    actors = defaultdict(set)
    log_dir = root / "sdk_storage/log"
    if log_dir.is_symlink() or log_dir.parent.is_symlink():
        return {}, {}
    for path in sorted(log_dir.glob("saman*.log")):
        if path.is_symlink() or not LOG.fullmatch(path.name):
            continue
        _claim(path, audit)
        try:
            with path.open("rb") as f:
                for line in f:
                    payload = line.partition(b"] ")[2]
                    office = payload.startswith(b"[neotix] [office-api-logger] ") and b'"eventName"' in payload
                    receipt = payload.startswith(b"[neotix] [agent-task] ") and payload.rstrip().endswith(LOCAL_RECEIPT.encode())
                    dispatcher = payload.startswith(b'[neotix] "Event: agent_sandbox_toolcall_exec ') and payload.rstrip().endswith(b'", source: (0)')
                    if not (office or receipt or dispatcher):
                        continue
                    begin, end = line.find(b"{"), line.rfind(b"}")
                    try:
                        event = json.loads(line[begin:end+1])
                    except (ValueError, UnicodeError):
                        count(audit, "invalid_sdk_events")
                        continue
                    if not isinstance(event, dict):
                        continue
                    if dispatcher:
                        if (event.get("status") == "start" and event.get("isNewSse") is True
                                and event.get("delivery") == "dispatcher"):
                            keys = [event.get(k) for k in ("toolCallID","sandboxId","agentId","conversationId")]
                            if all(isinstance(v,str) and v for v in keys):
                                call_id, sandbox, actor, cid = keys
                                starts[call_id].add((sandbox,actor))
                                actors[actor].add(cid)
                        continue
                    if office:
                        meta, name = event.get("meta"), event.get("eventName")
                        if event.get("version") != 1 or not isinstance(meta, dict):
                            continue
                        cid = meta.get("conversation_id") or meta.get("conversationId")
                        local = meta.get("send_local_message_id") or meta.get("localMessageId")
                        if cid and local:
                            mappings[str(local)].add(str(cid))
                        if not isinstance(name, str) or name not in LIFECYCLE:
                            continue
                        rid = meta.get("chat_session_id")
                        ts = meta.get("query_send_timestamp")
                        if not isinstance(rid, str) or type(ts) is not int or not (1_577_836_800_000 <= ts < 4_102_444_800_000):
                            continue
                        record = requests.setdefault((rid, ts), {"conversations": set(), "local_ids": set(),
                            "modes": set(), "started": False, "start_clock": set(), "end_clock": set()})
                        if cid:
                            record["conversations"].add(str(cid))
                        if local:
                            record["local_ids"].add(str(local))
                        if meta.get("mode_type"):
                            record["modes"].add(str(meta["mode_type"]))
                        record["started"] |= name in START
                        wall = _wall_clock(line, path)
                        if wall and name in START:
                            record["start_clock"].add((path.name, wall))
                        if wall and name == "on_message_session_end":
                            record["end_clock"].add((path.name, wall))
                    elif event.get("event") == "toolcall" and isinstance(data := event.get("data"), dict):
                        status, sandbox, tool = data.get("status"), data.get("sandbox_id"), data.get("name")
                        if not all(isinstance(v, str) and v for v in (status, sandbox, tool)):
                            continue
                        if status == "received" and not data.get("phase") and data.get("tcid") and data.get("agent_id"):
                            starts[str(data["tcid"])].add((sandbox, str(data["agent_id"])))
                        elif (data.get("phase") == "execution_settled" and data.get("toolCallID") and
                              status in {"success", "error", "failed", "cancelled"}):
                            results[str(data["toolCallID"])].add((sandbox, tool, status))
        except OSError as exc:
            audit.setdefault("unreadable_files", []).append({"path": str(path), "reason": type(exc).__name__})
    by_conversation = defaultdict(list)
    for (rid, ts), req in requests.items():
        if not req["started"]:
            continue
        ids = set(req["conversations"])
        for local in req["local_ids"]:
            ids.update(mappings[local])
        if len(ids) != 1:
            count(audit, "sdk_requests_without_unique_conversation")
            continue
        cid = ids.pop()
        actors[rid].add(cid)
        # The Chromium prefix has no zone. Use only elapsed local wall time
        # within this file/day as *correlation evidence* for the native demand.
        # It cannot provide an absolute UTC timestamp for a tool or reply.
        durations = [(end-start).total_seconds() for f, start in req["start_clock"]
                     for g, end in req["end_clock"] if f == g and start.date() == end.date()
                     and 0 <= (end-start).total_seconds() <= 3600]
        by_conversation[cid].append((rid, utc(ts), req["modes"], min(durations, default=0)))
    observations = {}
    for call_id, received in starts.items():
        if len(received) != 1:
            continue
        sandbox, actor = next(iter(received))
        settled = results.get(call_id, set())
        if len(settled) == 1:
            location, _, status = next(iter(settled))
            if location == sandbox and len(actors[actor]) == 1:
                observations[(next(iter(actors[actor])), call_id)] = (status, actor)
    return by_conversation, observations


def _entries(folder, audit):
    trajectory = folder / "trajectory.jsonl"
    if not trajectory.is_file() or trajectory.is_symlink():
        return []
    _claim(trajectory, audit)
    return rows(trajectory, audit)


def _segments(journal, audit):
    """A user boundary ends the previous segment, including unattributed machine inputs."""
    segments = []
    current = None
    preamble = []
    before_user = True
    for row in journal:
        role = row.get("role")
        if role == "user":
            before_user = False
            text, images, files = parts(row.get("content"))
            text = _clean(text)
            current = None
            if text or images or files:
                current = []
                segments.append((text, images, files, current))
            else:
                count(audit, "empty_or_injected_trajectory_users")
        elif role in ("assistant", "tool"):
            if current is not None:
                target = current
            elif before_user:
                target = preamble
            else:
                continue
            if role == "tool":
                target.append({"role":"tool", "tool_call_id":row.get("tool_call_id"), "content":row.get("content")})
            else:
                body, _, _ = parts(row.get("content"))
                target.append({"role":"assistant", "content":body, "tool_calls":row.get("tool_calls")})
    return preamble, segments


def _fill(turn, segment, receipts, cid, allow_callbacks, audit):
    calls, delivered = {}, set()
    for row in segment:
        if row.get("role") == "assistant":
            body, _, _ = parts(row.get("content"))
            add_text(turn, body)
            batch = row.get("tool_calls")
            for call in batch if isinstance(batch,list) else []:
                if not isinstance(call, dict) or not isinstance(fn := call.get("function"), dict):
                    continue
                mid, tool = call.get("id"), fn.get("name")
                if not all(isinstance(v, str) and v for v in (mid, tool)):
                    count(audit, "incomplete_tool_calls")
                    continue
                if mid in calls:
                    count(audit, "mirrored_tool_calls")
                    continue
                step = make_step(tool, fn.get("arguments") or {}, None, None, mid)
                calls[mid] = step
                turn["steps"].append(step)
        elif isinstance(mid := row.get("tool_call_id"), str) and mid in calls:
            delivered.add(mid)
            if row.get("content") is not None:
                calls[mid]["result"] = visible_payload(row["content"])
    for mid, step in calls.items():
        if mid in delivered:
            step["result_observed"] = True
        # Role=tool proves delivery only. A named client callback with the exact
        # ID, sandbox and confirmed terminal state supplies separate outcome evidence.
        callback = receipts.get((cid, mid)) if allow_callbacks else None
        if callback:
            status, _ = callback
            finish_step(step, None, failed=status != "success")
            step["outcome_source"] = "local_execution_settled"
            count(audit, "confirmed_local_outcomes")
        if step["timestamp"] is None:
            count(audit, "steps_without_native_utc_time")


def _session(client, cid, group, source, state, uncertain, *, text_observed=True):
    for turn in group:
        turn["ended_at"] = turn["timestamp"]  # Last observed UTC event for this turn.
    return dict(client=client, session_id=cid, source_path=str(source), source_format="doubao_work_local",
                workspace_path="", started_at=group[0]["timestamp"], ended_at=group[-1]["ended_at"],
                time_status=state, ownership_status="unverified" if uncertain else "local_native",
                tools_observed=False, text_observed=text_observed, turns=group)


def _native(path, receipts, sdk, audit, allow_callbacks=True):
    client, conversation, actor = _layout(path)
    cid = conversation.name
    if not MAIN.fullmatch(actor.name):
        count(audit, "child_trajectories_excluded")
        return
    if any(parent.is_symlink() for parent in [path, *path.parents[:8]]):
        count(audit, "symlink_sources_skipped")
        return
    demands = _demands(path.parent/"assignment.md", audit)
    preamble, segments = _segments(_entries(path.parent, audit), audit)
    # Never infer a turn date from the computer clock, file mtime or publication date.
    demand_by_text = defaultdict(list)
    for index, (_, text) in enumerate(demands):
        demand_by_text[_key(text)].append(index)
    seen = defaultdict(int)
    ordered = []
    for text, images, files, block in segments:
        key = _key(text)
        seen[key] += 1
        indices = demand_by_text.get(key, [])
        ordered.append((indices[seen[key]-1] if seen[key] <= len(indices) else None, text, images, files, block))
    # Repeated text with missing delimiters cannot reliably be aligned by position.
    for i, (index, text, images, files, block) in enumerate(ordered):
        if index is not None and seen[_key(text)] != len(demand_by_text[_key(text)]):
            ordered[i] = (None, text, images, files, block)
    aligned = {idx: (images, files, block) for idx, _, images, files, block in ordered if idx is not None}
    explicitly_delimited = set(aligned)
    # The first demand can be persisted separately from the trajectory, whose
    # initial rows then start with the assistant. Limit this to one first demand.
    if preamble and demands and 0 not in aligned and (len(demands)==1 or min(aligned, default=-1)==1):
        aligned[0] = (0, [], preamble)
    buckets = defaultdict(list)
    def matches_request(stamp, start, seconds):
        if not stamp:
            return False
        return 0 <= (datetime.fromisoformat(stamp) - datetime.fromisoformat(start)).total_seconds() <= seconds

    valid_sdk = [(rid, stamp, duration) for rid, stamp, modes, duration in sdk if not modes or modes == {"work_task"}]
    # Ambiguous IDs must not make a file modification appear successful in a
    # different round merely because both calls happened inside one conversation.
    call_ids = Counter(call.get("id") for block in [preamble, *(s[3] for s in segments)] for row in block
                       if row.get("role") == "assistant" and isinstance(row.get("tool_calls"), list)
                       for call in row["tool_calls"] if isinstance(call,dict) and isinstance(call.get("id"),str))
    receipts = {k:v for k,v in receipts.items() if k[0]==cid and call_ids[k[1]]==1}

    for i, (ts, text) in enumerate(demands):
        listed = i in aligned
        # A trailing missing trajectory / SDK submit is kept for ownership review;
        # assignment headings alone could also come from automated work.
        matching = [rid for rid, stamp, duration in valid_sdk if matches_request(ts, stamp, duration)]
        confirmed = i in explicitly_delimited or len(matching) == 1
        turn = make_turn(ts, text)
        turn["user_message_id"] = f"{cid}/{actor.name}/demand/{i}"
        if listed:
            images, files, block = aligned[i]
            turn.update(image_count=images, attached_files=files)
            _fill(turn, block, receipts, cid, allow_callbacks, audit)
        if ts:
            buckets[("dated",not confirmed)].append(turn)
        else:
            buckets[("undated",not confirmed)].append(turn)
    for j, (idx, text, images, files, block) in enumerate(ordered):
        if idx is not None:
            continue
        if _key(text) in demand_by_text:
            count(audit, "ambiguous_trajectory_delimiters")
            continue
        turn = make_turn(None, text)
        turn.update(user_message_id=f"{cid}/{actor.name}/row/{j}", image_count=images, attached_files=files)
        _fill(turn, block, receipts, cid, allow_callbacks, audit)
        buckets[("undated",False)].append(turn)
    for (state, uncertain), group in buckets.items():
        group.sort(key=lambda t:t["timestamp"] or "")
        yield _session(client, cid, group, path, state, uncertain)


def matches_discovered(path, head):
    layout = _layout(path)
    return bool(layout and (path.name=="trajectory.jsonl" or not (path.parent/"trajectory.jsonl").is_file()))


def read_discovered(path, audit):
    yield from _native(path, {}, [], audit, allow_callbacks=False)


def _product(root, namespace, client, audit):
    sdk, receipts = _sdk_events(root,audit)
    profiles = [p for p in root.iterdir() if p.is_dir() and not p.is_symlink()
                and (p.name=="Default" or re.fullmatch(r"Profile \d+",p.name))]
    native = defaultdict(list)
    for profile in sorted(profiles):
        sessions = profile/namespace/"agent_mode/workspace/.sessions"
        if not sessions.is_dir():
            continue
        for file in sorted(sessions.glob("*/agents/*/system/trajectory.jsonl")):
            _claim(file,audit)
            if MAIN.fullmatch(file.parents[1].name):
                native[file.parents[3].name].append(file)
            else:
                count(audit,"child_trajectories_excluded")
        for file in sorted(sessions.glob("*/agents/*/system/assignment.md")):
            _claim(file,audit)
            if not file.with_name("trajectory.jsonl").is_file() and MAIN.fullmatch(file.parents[1].name):
                native[file.parents[3].name].append(file)
    for cid, files in native.items():
        if len(files)>1:
            count(audit, "ambiguous_profile_or_main_actors")
        for file in files:
            records = _native(file, receipts, sdk.get(cid,[]), audit, allow_callbacks=len(files)==1)
            for result in records:
                if len(files)>1:
                    result["session_id"]=cid + "/" + file.parents[7].parent.name + "/" + file.parents[1].name
                    result["ownership_status"]="unverified"
                yield result
    for cid, requests in sdk.items():
        if cid in native:
            continue
        group=[]
        for rid,ts,modes,_ in sorted(requests,key=lambda r:r[1]):
            if client=="doubao_app_work" and modes!={"work_task"}:
                continue
            if modes and modes!={"work_task"}:
                continue
            turn=make_turn(ts,"")
            turn["user_message_id"]=rid
            group.append(turn)
        if group:
            count(audit,"sdk_only_requests_without_human_text",len(group))
            yield _session(client,cid,group,root/"sdk_storage/log","dated",True,text_observed=False)


def parse(home, audit):
    for product, namespace in (("DoubaoWork",".doubaowork"),("Doubao",".doubao")):
        for root in (home/"Library/Application Support"/product, home/"AppData/Local"/product/"User Data"):
            if root.is_dir() and not root.is_symlink():
                audit.setdefault("protected_roots",[]).append(str(root))
                yield from _product(root,namespace,NAMESPACES[namespace],audit)
    audit["available"]=bool(audit.get("protected_roots"))
    audit["claimed_paths"]=sorted(set(audit.get("claimed_paths",[])))
