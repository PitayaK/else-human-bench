"""Evidence shared by M1–M5. No reads from a live client or filesystem."""
import re
from typing import NamedTuple

from .facts import instant, normalize_path, paths_for


def session_key(session):
    return (session["client"], session["session_id"])


def tool_history_complete(turn):
    # An older snapshot with an empty list does not establish absence of calls.
    return turn.get("tool_history_status") == "complete"


def session_steps(session):
    for turn in session["turns"]:
        yield from turn["steps"]
    yield from session.get("unassigned_steps", [])


CONTROL = {"updateplan", "todowrite", "todoread", "askuserquestion", "requestuserinput",
           "requestuserinputasync", "enterplanmode", "exitplanmode", "sleep", "wait", "waitagent",
           "todolist", "creategoal", "getgoal", "updategoal", "listagents"}


_TOOL_REF = re.compile(r"\btools\.([A-Za-z_]\w*)")
_WRITE_STDIN_CALL = re.compile(r"\btools\.write_stdin\s*\(\s*\{([^}]*)\}\s*\)", re.S)
_EMPTY_CHARS = re.compile(r"""(?:["']?chars["']?)\s*:\s*(?:""|''|``)(?=\s*[,}])""")
_SERVER_CMD = re.compile(
    r"(?:^|[;&|\n]\s*)(?:(?:[A-Za-z_]\w*=\S+\s+)*)"
    r"(?:(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:dev|start(?::[\w:-]+)?|preview)\b"
    r"|(?:npx|bunx)\s+(?:vite|next\s+dev|serve|http-server)\b"
    r"|python3?\s+-m\s+http\.server\b"
    r"|node\s+[^\n;|&]*(?:server\.m?js|serve-preview|run-framework\.mjs\s+dev)\b"
    r"|(?:uvicorn|flask\s+run)\b)"
    r"|ThreadingHTTPServer",
    re.I,
)
_SHELL_TOOLS = {"execcommand", "bash", "shell", "commandexecution", "runshellcommand", "terminal"}


def _is_empty_write_stdin_wrapper(step):
    cmd = step.get("command") or ""
    if not isinstance(cmd, str) or "tools.write_stdin" not in cmd:
        return False
    refs = set(_TOOL_REF.findall(cmd))
    if refs != {"write_stdin"}:
        return False
    calls = list(_WRITE_STDIN_CALL.finditer(cmd))
    if not calls or len(calls) != cmd.count("tools.write_stdin"):
        return False
    return all(_EMPTY_CHARS.search(match.group(1)) for match in calls)


def _is_launch_receipt(step):
    res = step.get("result")
    text = (res if isinstance(res, str) else
            res[0].get("text", "") if isinstance(res, list) and res and isinstance(res[0], dict) else "")
    if isinstance(text, str):
        head = text[:500]
        if head.startswith("Script running with cell ID ") or re.search(r"(?m)^Process running with session ID \d+", head):
            return True
    if isinstance(res, dict) and res.get("session_id") and res.get("exit_code") is None:
        return True
    return False


def is_execution(step):
    name = step["tool_name"].rsplit(".", 1)[-1].lower().replace("_", "")
    args = step.get("arguments")
    if name == "writestdin" and isinstance(args, dict) and args.get("chars") == "":
        return False
    if name == "exec" and _is_empty_write_stdin_wrapper(step):
        return False
    return not (step.get("is_control_only") or name in CONTROL or step.get("is_system_injected"))


def interval(started, ended):
    start, end = instant(started), instant(ended)
    if start is not None and end is not None and end >= start:
        return start.timestamp(), end.timestamp()
    return None


def step_interval(step):
    if not is_execution(step) or step.get("start_observed") is not True:
        return None
    if step.get("end_observed") is False or _is_launch_receipt(step):
        return None
    span = interval(step.get("timestamp"), step.get("ended_at"))
    if span is None:
        return None
    name = step["tool_name"].rsplit(".", 1)[-1].lower().replace("_", "")
    if span[1] - span[0] > 600 and name in _SHELL_TOOLS and _SERVER_CMD.search(step.get("command") or ""):
        return None
    return span


def _native_intervals(records):
    for record in records:
        span = interval(record.get("started_at"), record.get("ended_at"))
        if span is not None:
            yield span


def merged(spans):
    result = []
    for start, end in sorted(spans):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def execution_intervals(turn):
    spans = list(_native_intervals(turn.get("execution_intervals", [])))
    for step in turn["steps"]:
        span = step_interval(step)
        if span is not None:
            spans.append(span)
    for child in turn.get("delegated_executions", []):
        for step in child.get("steps", []):
            span = step_interval(step)
            if span is not None:
                spans.append(span)
    spans = merged(spans)
    for pause_start, pause_end in merged(_native_intervals(turn.get("pause_intervals", []))):
        remaining = []
        for start, end in spans:
            if pause_end <= start or end <= pause_start:
                remaining.append((start, end))
            else:
                if start < pause_start:
                    remaining.append((start, pause_start))
                if pause_end < end:
                    remaining.append((pause_end, end))
        spans = remaining
    return spans


class Material(NamedTuple):
    key: tuple
    label: str
    kind: str
    asset_kind: str


def material_events(step, action, session, home):
    """Report each target once per operation, including native remote object IDs."""
    seen = {}
    for path in paths_for(step, action, session.get("workspace_path"), home):
        item = Material(("file", path), path, "file", "")
        seen[item.key] = item
    for record in step.get("material_objects", []):
        if record.get("action") != action or not record.get("id"):
            continue
        scope = str(record.get("scope") or session["client"])
        object_id = str(record["id"])
        if record.get("kind") == "file":
            path = normalize_path(object_id, session.get("workspace_path"), home)
            if path is None:
                continue
            item = Material(("file", path), path, "file", str(record.get("asset_kind") or ""))
        else:
            item = Material(("object", scope, object_id), object_id,
                            str(record.get("kind") or "unknown"), str(record.get("asset_kind") or ""))
        seen[item.key] = item
    return list(seen.values())
