"""Canonical values and static decoding of recorded tool calls. Never run a command from a log."""
import hashlib
import json
import os
import re
import shlex
from pathlib import PurePath

from pipeline.redaction import redact_text


def usage(input_tokens=0, cache_read_tokens=0, cache_write_tokens=0, output_tokens=0,
          total_tokens=None, is_exact_split=True):
    counts = dict(input_tokens=input_tokens, cache_read_tokens=cache_read_tokens,
                  cache_write_tokens=cache_write_tokens, output_tokens=output_tokens)
    return dict(**counts, total_tokens=sum(v or 0 for v in counts.values())
                if total_tokens is None else total_tokens, is_exact_split=is_exact_split,
                is_observed=True)


def make_turn(timestamp, user_text, model_name=None):
    return dict(timestamp=timestamp, user_text=user_text, model_name=model_name,
                image_count=0, attached_files=[], assistant_text="", duration_sec=None,
                steps=[], usage={**usage(is_exact_split=False), "is_observed": False})


def visible_payload(value):
    """Project transcript attachments onto their non-binary, user-visible evidence."""
    if isinstance(value, list):
        return [visible_payload(item) for item in value]
    if isinstance(value, dict):
        kind = str(value.get("type") or value.get("content_type") or "").lower()
        if kind in {"thinking", "redacted_thinking", "reasoning", "reasoning_recap"}:
            return {"type": kind, "content_status": "not_user_visible"}
        if kind in {"image", "input_image", "image_url", "audio", "base64"} or str(
                value.get("mimeType") or value.get("mime_type") or "").startswith(("image/", "audio/", "video/")):
            return {key: value[key] for key in ("type", "mimeType", "mime_type", "filename", "path")
                    if isinstance(value.get(key), str)} | {"content_status": "attachment"}
        return {key: visible_payload(item) for key, item in value.items()
                if key not in {"encrypted_content", "reasoningContent", "encrypted_reasoning"}}
    if isinstance(value, str) and value.startswith(("data:image/", "data:audio/", "data:video/")):
        return {"content_status": "attachment", "media_type": value.partition(";")[0].partition(",")[0]}
    return value


def _path(value, cwd):
    # Lexical only: paths in old workspaces may no longer exist. No live symlink lookup.
    if not isinstance(value, str) or not value or any(c in value for c in "\x00\r\n$*`|<>"):
        return None
    if value.startswith(("-", "{", "[", "http:", "https:", "/dev/", "/proc/", "/sys/")):
        return None
    if value.startswith("~"):
        return os.path.normpath(value)
    if not os.path.isabs(value) and not cwd:
        return None
    return os.path.normpath(os.path.join(cwd or "", value))


# Recognise a deliberately small literal shell grammar. Tokens retain whether
# punctuation was quoted, so e.g. echo '>' cannot turn an argument into a write.
_SHELL_TOKEN = re.compile(r"""(?P<space>[ \t\r]+)|(?P<comment>\#[^\n]*)|(?P<fd>\d+(?=[<>]))|
    (?P<op>\n|&&|\|\||>>|<<<|<<-?|>&|<&|&>|[<>;|&])|
    (?P<word>(?:'[^']*'|"(?:\\.|[^"\\])*"|\\.|[^\s;&|()<>'"\\])+)
    """, re.X)
_SHELL_CONTROL = {"if", "then", "elif", "else", "fi", "for", "do", "done", "case", "esac",
                  "while", "until", "function", "!", "{", "}"}
_SCRIPT_EXT = {".py", ".sh", ".bash", ".zsh", ".js", ".ts", ".cjs", ".mjs", ".rb", ".pl"}


def _tokens(line):
    tokens = []
    pos = 0
    for match in _SHELL_TOKEN.finditer(line):
        if match.start() != pos:
            return []  # Unsupported syntax, e.g. a subshell or unclosed quote.
        pos = match.end()
        if match.lastgroup == "word":
            try:
                [word] = shlex.split(match.group(), comments=False)
            except ValueError:
                return []
            tokens.append(("word", word))
        elif match.lastgroup == "op":
            tokens.append(("op", match.group()))
    return tokens if pos == len(line) else []


def _literal_operands(exe, argv):
    """Drop option values before identifying explicit file operands to read."""
    positionals = []
    takes_arg = {"-n", "-c"} if exe in ("head", "tail") else set()
    skip_options = False
    if exe in ("rg", "grep"):
        if any(x in argv for x in ("--files", "--type-list", "--help", "--version", "-f", "--file")):
            return []
        takes_arg = {"-A", "-B", "-C", "-m", "-g", "--glob", "-t", "-T", "--type", "--type-not",
                     "--context", "--after-context", "--before-context", "--max-count", "--color",
                     "--max-depth", "--max-filesize", "--iglob", "--encoding", "-e", "--regexp",
                     "--include", "--exclude", "--exclude-dir", "--threads", "-j"}
    if exe == "sed":
        if any(w.startswith("-i") or w in ("-f", "--file") for w in argv):
            return []
        takes_arg = {"-e", "--expression"}
    i = 0
    while i < len(argv):
        w = argv[i]
        if skip_options:
            positionals.append(w)
        elif w == "--":
            skip_options = True
        elif w in takes_arg:
            i += 1
        elif not w.startswith("-"):
            positionals.append(w)
        i += 1
    if exe in ("grep", "rg", "sed") and not any(
        w in ("-e", "--regexp", "--expression") or w.startswith(("--regexp=", "--expression=")) for w in argv
    ):
        positionals = positionals[1:]
    return [w for w in positionals if w != "." and not w.endswith("/") and ("/" in w or PurePath(w).suffix)]


def _shell(command, cwd):
    """Decode successful literal operations only. Ignore ambiguous branches and embedded programs."""
    reads, writes, invokes = [], [], []
    empty = ([], [], [])
    if not isinstance(command, str):
        return empty
    source = command.strip().replace("\\\n", "")
    # Never parse the body of a heredoc as shell. For a single final heredoc,
    # the shell can still expose a literal redirect on the command line itself.
    if "\n" in source:
        first, rest = source.split("\n", 1)
        heredoc = re.search(r"""(?<!<)<<-?\s*(['"]?)([a-zA-Z_]\w*)\1(?:\s|$)""", first)
        if heredoc:
            lines = rest.splitlines()
            delimiters = [i for i, line in enumerate(lines) if line.lstrip("\t") == heredoc[2]]
            if delimiters != [len(lines) - 1]:
                return empty
            source = first
        elif "<<" in source:
            return empty
    tokens = _tokens(source)
    segments, group = [], []
    for kind, value in tokens:
        if kind == "op" and value in ("||", "|", "&", ";", "\n"):
            # Only a pure && chain's final status can confirm every command completed.
            # With other control flow the runner does not report each command's outcome.
            return empty
        if kind == "op" and value == "&&":
            if not group:
                return empty
            segments.append(group)
            group = []
        else:
            group.append((kind, value))
    if not group:
        return empty
    segments.append(group)
    for segment in segments:
        argv = []
        redirected = []
        i = 0
        while i < len(segment):
            kind, value = segment[i]
            if kind == "word":
                argv.append(value)
            else:
                if i+1 >= len(segment) or segment[i+1][0] != "word":
                    return empty
                target = segment[i+1][1]
                i += 1
                if value in (">", ">>", "&>"):
                    redirected.append(target)
                elif value == "<":
                    reads.append(_path(target, cwd))
                elif value not in ("<<", "<<-", "<<<", ">&", "<&"):
                    return empty
            i += 1
        if not argv:
            return empty
        exe = PurePath(argv[0]).name
        if exe in _SHELL_CONTROL:
            return empty
        writes.extend(_path(w, cwd) for w in redirected)
        args = argv[1:]
        if exe == "cd":
            if len(args) != 1:
                return empty
            cwd = _path(args[0], cwd)
            if not cwd:
                return empty
        elif exe in ("cat", "head", "tail", "sed", "grep", "rg", "less", "wc"):
            reads.extend(_path(w, cwd) for w in _literal_operands(exe, args))
        elif exe in ("bash", "sh", "zsh", "node", "python", "python3", "ruby", "perl"):
            # -c/-e/-m, stdin and runtime flags consume their own arguments;
            # only an explicit first script can be credited without executing it.
            if args and not args[0].startswith("-") and PurePath(args[0]).suffix.lower() in _SCRIPT_EXT:
                invokes.append(_path(args[0], cwd))
        elif "/" in argv[0] and PurePath(argv[0]).suffix.lower() in _SCRIPT_EXT:
            invokes.append(_path(argv[0], cwd))
        elif exe == "touch":
            if all(not a.startswith("-") for a in args):
                writes.extend(_path(a, cwd) for a in args)
        elif exe == "cp" and len(args) == 2 and all(not a.startswith("-") for a in args):
            src, dest = args
            # Explicit filenames only. A directory destination needs filesystem
            # state that cannot be reconstructed from the shell invocation.
            if not dest.endswith("/") and PurePath(dest).suffix:
                reads.append(_path(src, cwd))
                writes.append(_path(dest, cwd))
    return reads, writes, invokes


def _patch_paths(patch, cwd):
    # Delete entries aren't modifications/creations for M3/M5.
    return [_path(p, cwd) for p in re.findall(r"^\*\*\* (?:Update File|Add File|Move to): (.+)$",
                                               patch, re.MULTILINE)]


# Only the literal "text(await tools.exec_command({...}))" receipt has a
# one-to-one relationship with a child command. Other JS remains opaque.
_DIRECT_WRAPPER = re.compile(r"\s*text\(\s*await\s+tools\.exec_command\s*\((\{.*\})\)\s*\)\s*;?\s*", re.S)
_LITERAL_FIELD = re.compile(
    r"""\s*(?:"(?P<quoted>\w+)"|(?P<bare>\w+))\s*:\s*(?P<value>"(?:\\.|[^"\\])*"|`[^`\\]*`|'[^'\\]*'|-?\d+|true|false|null)\s*(?P<comma>,|$)""", re.S
)


def _single_exec(code):
    match = _DIRECT_WRAPPER.fullmatch(code)
    if not match:
        return None
    raw, offset, fields = match[1][1:-1], 0, {}
    while offset < len(raw):
        field = _LITERAL_FIELD.match(raw, offset)
        if not field:
            return None
        key = field["bare"] or field["quoted"]
        if key in fields:
            return None
        value = field["value"]
        if value.startswith(("`", "'")):
            if value.startswith("`") and "${" in value:
                return None
            value = value[1:-1]
        else:
            try:
                value = json.loads(value)
            except ValueError:
                return None
        fields[key] = value
        offset = field.end()
    if not isinstance(fields.get("cmd"), str) or not isinstance(fields.get("workdir", ""), str):
        return None
    return fields


def _wrapper_receipt(result):
    if isinstance(result, list):
        blocks = [b.get("text") for b in result if isinstance(b, dict)]
        if len(blocks) != 2 or not all(isinstance(x, str) for x in blocks):
            return None
        header, payload = blocks
        if not header.startswith("Script completed"):
            return None
    elif isinstance(result, str) and result.startswith("Script completed") and "\nOutput:\n" in result:
        payload = result.split("\nOutput:\n", 1)[1]
    else:
        return None
    try:
        receipt = json.loads(payload)
    except ValueError:
        return None
    if isinstance(receipt, dict) and isinstance(receipt.get("chunk_id"), str) and type(receipt.get("exit_code")) is int:
        return receipt["exit_code"]
    return None


def make_step(tool_name, arguments, timestamp, workspace_path, call_id=None):
    name = str(tool_name or "unknown")
    key = name.rsplit(".", 1)[-1].lower().replace("_", "")
    arg = arguments
    if isinstance(arg, str):
        try:
            arg = json.loads(arg)
        except ValueError:
            pass
    fields = arg if isinstance(arg, dict) else {}
    cwd = fields.get("workdir") or fields.get("cwd") or workspace_path
    literal = arg if isinstance(arg, str) else ""
    cmd = fields.get("cmd") or fields.get("command") or ""
    if isinstance(cmd, list):
        cmd = shlex.join(str(x) for x in cmd)
    if not isinstance(cmd, str):
        cmd = ""
    category = "other"
    reads, writes, invokes = [], [], []
    skill = None
    p = _path(fields.get("file_path") or fields.get("path") or fields.get("notebook_path")
              or fields.get("filePath"), cwd)
    if key in ("write", "writefile", "edit", "editfile", "multiedit", "notebookedit", "strreplacefile"):
        category = "write"
        writes.append(p)
    elif key in ("read", "readfile", "readmediafile", "viewimage", "openimage", "viewfile"):
        category = "read"
        reads.append(p)
    elif key in ("applypatch", "patch"):
        category = "write"
        writes.extend(_patch_paths(literal or fields.get("patch","") or fields.get("input",""), cwd))
    elif key in ("bash", "execcommand", "shell", "commandexecution", "runshellcommand", "terminal"):
        category = "execute"
        reads, writes, invokes = _shell(cmd, cwd)
    elif key in ("skill", "loadskill", "useskill"):
        category = "skill"
        skill = fields.get("skill") or fields.get("name") or None
    elif key in ("websearch", "webfetch", "search", "glob", "grep"):
        category = "search"
    elif key == "exec":
        category = "execute"
        code = literal or fields.get("code", "")
        cmd = code if isinstance(code, str) else ""
    def unique(seq):
        return list(dict.fromkeys(v for v in seq if v))
    reads, writes, invokes = map(unique, (reads, writes, invokes))
    summary = cmd or next((fields[k] for k in ("description", "query", "pattern", "url", "prompt")
                           if isinstance(fields.get(k), str)), "")
    fingerprint = cmd or json.dumps(arg, sort_keys=True, ensure_ascii=False)
    step = dict(tool_name=name, category=category, target_paths=unique([*reads, *writes, *invokes]),
                read_paths=reads, write_paths=writes, invoked_paths=invokes,
                is_write=bool(writes), is_error=False, outcome="unknown", skill_invoked=skill,
                call_id=call_id, timestamp=timestamp, command=cmd, summary=redact_text(summary)[:600],
                arguments=visible_payload(arguments),
                command_fingerprint=hashlib.sha256(fingerprint.encode()).hexdigest())
    if key == "exec":
        wrapped = _single_exec(cmd)
        step["wrapper_evidence"] = "opaque"
        if wrapped:
            step["wrapper_evidence"] = "single_command_pending"
            step["wrapper_command"] = wrapped["cmd"]
            step["wrapper_workspace"] = wrapped.get("workdir") or cwd
    return step


_EXIT = re.compile(r"(?im)^\s*(?:Process exited with code|Exit code:|exited with status)\s*(-?\d+)\b")
_RUNNING = re.compile(r"(?m)^Process running with session ID \d+")


def launch_receipt(result):
    """A PTY or script handle precedes completion. Ignore examples printed in stdout."""
    if isinstance(result, dict):
        return bool(result.get("session_id") and result.get("exit_code", result.get("exitCode")) is None)
    if isinstance(result, list) and result and isinstance(result[0], dict):
        result = result[0].get("text")
    if not isinstance(result, str):
        return False
    header = result[:500].partition("\nOutput:")[0]
    return header.startswith("Script running with cell ID ") or bool(_RUNNING.search(header) and not _EXIT.search(header))


def finish_step(step, result, failed=None):
    """Apply an observed tool receipt, using structured status or an anchored runner exit code."""
    if result is not None:
        step["result"] = visible_payload(result)
    elif failed is None:
        return step
    leaf = step["tool_name"].rsplit(".", 1)[-1].replace("_", "").lower()
    may_launch = step.get("wrapper_evidence") or leaf in {"execcommand", "writestdin"}
    if failed is not True and may_launch and launch_receipt(result):
        step["end_observed"] = False
        return step
    if step.get("wrapper_evidence"):
        if failed is True:
            step.update(is_error=True, outcome="error")
            return step
        code = _wrapper_receipt(result) if step["wrapper_evidence"] == "single_command_pending" else None
        if code is None:
            return step
        step["wrapper_evidence"] = "inner_exit_code"
        step.update(is_error=(code != 0), outcome="success" if code == 0 else "error")
        if code == 0:
            child = make_step("exec_command", {"cmd": step["wrapper_command"]}, step["timestamp"],
                              step["wrapper_workspace"])
            for key in ("is_write", "target_paths", "read_paths", "write_paths", "invoked_paths"):
                step[key] = child[key]
        return step
    if failed is None:
        failed = False
        code = None
        if isinstance(result, dict):
            failed = bool(result.get("is_error") or result.get("isError") or result.get("error"))
            code = result.get("exit_code", result.get("exitCode"))
            failed |= isinstance(code, int) and code != 0
        body = result if isinstance(result, str) else ""
        if not isinstance(code, int) and isinstance(result, dict) and isinstance(result.get("output"), str):
            body = result["output"]
        if isinstance(result, list):
            body = "\n".join(x.get("text", "") for x in result if isinstance(x, dict)
                             and isinstance(x.get("text"), str))
        runner = step.get("category") == "execute" or leaf == "writestdin"
        m = _EXIT.search(body[:1000].partition("\nOutput:")[0]) if runner else None
        if m:
            failed |= int(m[1]) != 0
        failed |= body.startswith(("apply_patch verification failed:", "Failed to read file to update",
                                   "exec_command failed:", "Tool execution failed:", "Error executing tool"))
    step.update(is_error=bool(failed), outcome="error" if failed else "success")
    return step
