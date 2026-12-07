"""Read DSH v4 event streams. Never execute recorded tool calls or extract archives to disk."""
import json
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from ._transcript import add_text, count, decision_gate, parts, resolve_gate, touch, utc, close_turn
from .common import make_step, finish_step, make_turn, usage

try:
    from compression import zstd
except ImportError:
    zstd = None

MAGIC = b"\x28\xb5\x2f\xfd"
READ_ERRORS = (OSError, ValueError, EOFError, BadZipFile, RuntimeError)
if zstd is not None:
    READ_ERRORS += (zstd.ZstdError,)


def is_header(record):
    return (isinstance(record, dict) and record.get("type") == "session"
            and {"version", "id", "createdAt", "delegationDepth"} <= record.keys())


def matches_discovered(path, head):
    if path.suffix.lower() == ".dsh":
        return True
    if head.startswith(MAGIC):
        if path.name.startswith("session.v") and path.name.endswith((".jsonl.zstd", ".jsonl.zst")):
            return True
        if zstd is None:
            return False
        try:
            head = zstd.ZstdDecompressor().decompress(head, max_length=16384)
        except zstd.ZstdError:
            return False
    if not head.lstrip().startswith(b"{"):
        return False
    try:
        return is_header(json.loads(head.splitlines()[0]))
    except (ValueError, UnicodeError, IndexError):
        return False


def _lines(stream, audit):
    for line in stream:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (ValueError, UnicodeError):
            count(audit, "malformed_rows")
            continue
        if isinstance(record, dict):
            yield record


def _add_measurement(turn, raw, audit, source, timestamp, step_started):
    if not isinstance(raw, dict):
        return
    keys = ("inputTokens", "cacheReadTokens", "cacheWriteTokens", "outputTokens")
    values = [raw.get(k) for k in keys]
    total = raw.get("totalTokens")
    if type(total) != int or total < 0:
        count(audit, "invalid_usage")
        return
    exact = all(type(v) == int and v >= 0 for v in values) and sum(values) == total
    measured = usage(*values) if exact else usage(None, None, None, None, total, False)
    event = dict(**measured, model_name=source.get("model"), provider=source.get("provider"),
                 timestamp=timestamp, is_single_request=True)
    if step_started and step_started <= timestamp:
        event["request_not_before"] = step_started
    turn.setdefault("usage_events", []).append(event)
    old = turn["usage"]
    if exact and (not old["is_observed"] or old["is_exact_split"]):
        for k, value in zip(("input_tokens","cache_read_tokens","cache_write_tokens","output_tokens"), values):
            old[k] += value
        old.update(total_tokens=old["total_tokens"] + total, is_observed=True, is_exact_split=True)
    else:
        turn["usage"] = usage(None, None, None, None, total_tokens=old["total_tokens"] + total, is_exact_split=False)


def _decode(stream, label, audit):
    events = _lines(stream, audit)
    header = next(events, None)
    if not is_header(header) or header["version"] != 4:
        count(audit, "unsupported_format")
        return
    if header["delegationDepth"] != 0:
        count(audit, "delegated_sessions")
        return
    turns, calls, messages, sequences = [], {}, set(), set()
    active = model = title = None
    step_starts = {}
    native_open, gates = set(), {}
    native_humans = {}
    unattached = make_turn(None, "")
    unassigned_messages = []
    errors_before = audit.get("malformed_rows",0) + audit.get("rows_without_time",0)
    seeded = bool(header.get("isSeeded"))
    for event in events:
        typ, data, seq = event.get("type"), event.get("data"), event.get("seq")
        if not isinstance(data, dict):
            continue
        if seq is not None and seq in sequences:
            count(audit, "repeated_sequences")
            continue
        if seq is not None:
            sequences.add(seq)
        if typ == "session/end-seed":
            seeded = False
        if seeded:
            continue
        if typ == "session/title":
            title = data.get("title")
        if typ == "request/context":
            model = data.get("model")
        ts = utc(event.get("time"))
        if not ts:
            count(audit, "rows_without_time")
            continue
        # DSH numbers steps within each turn. The matched start precedes the
        # request; assistant/message time follows it. Neither is a network clock.
        step_key = data.get("turn"), data.get("step")
        native = str(data["turn"]) if type(data.get("turn")) in (int,str) else None
        locator = {"path":str(label), "seq":seq}
        if typ == "turn/start" and native is not None:
            native_open.add(native)
        candidates = native_humans.get(native, [])
        owner = candidates[0] if len(candidates)==1 else None
        if native is None or (not native_humans and not native_open):
            owner = active
        if typ == "approval/asked" and data.get("id"):
            cid = data.get("callId")
            owner = calls[cid][1] if cid in calls else owner
            gates[data["id"]] = decision_gate(owner, "approval", data["id"], ts, call_id=cid, locator=locator)
        if typ == "approval/decided" and data.get("id") in gates:
            resolve_gate(gates.pop(data["id"]),ts,decision=data.get("outcome"),locator=locator)
        if typ == "step/start" and all(type(part) is int for part in step_key):
            step_starts[step_key] = ts
        if typ == "user/message":
            if (data.get("source") or {}).get("kind") != "user":
                count(audit, "injected_user_envelopes")
                continue
            body, images, files = parts(data.get("content"))
            uid = data.get("id")
            if (uid and uid in messages) or not (body.strip() or images or files):
                continue
            if uid:
                messages.add(uid)
            active = make_turn(ts, body, model)
            active.update(user_message_id=uid, image_count=images, attached_files=files,source_locator=locator)
            run = native if native is not None else next(iter(native_open)) if len(native_open)==1 else None
            if run is not None:
                active["native_turn_id"] = run
                native_humans.setdefault(run,[]).append(active)
            turns.append(active)
        elif typ == "tool/result":
            result = data.get("message") or {}
            entry = calls.get(result.get("toolCallId"))
            if entry:
                step, owner = entry
                if "isError" in result:
                    finish_step(step, result.get("content"), failed=bool(result["isError"]))
                step["ended_at"] = ts
                step["result_locator"] = locator
                if owner is not None:
                    touch(owner, ts)
        elif active is not None or native in native_humans:
            if typ == "assistant/message":
                msg = data.get("message") or {}
                mid = msg.get("id")
                if mid and mid in messages:
                    continue
                if mid:
                    messages.add(mid)
                body = parts(msg.get("content"))[0]
                if owner is not None:
                    add_text(owner, body, ts, mid)
                elif body:
                    unassigned_messages.append(dict(role="assistant",text=body,id=mid,timestamp=ts,
                                                    native_turn_id=native,source_locator=locator))
                # These are timestamps of actual model streaming chunks. step/start
                # and step/end may enclose calls and approvals outside the model.
                ticks = [utc(item.get("time")) for item in data.get("stream") or []
                         if isinstance(item,dict) and item.get("type")=="chunk"]
                if (owner is not None and native is not None and owner.get("native_turn_id") == native and
                        len(ticks)>=2 and all(ticks) and ticks==sorted(ticks) and ticks[-1] > ticks[0]):
                    owner.setdefault("model_intervals",[]).append(dict(started_at=ticks[0],ended_at=ticks[-1],
                        evidence="native_model_stream",source_locator=locator,result_locator=locator,id=mid))
                source = msg.get("source") if isinstance(msg.get("source"), dict) else {}
                if owner is not None:
                    owner["model_name"] = source.get("model") or model
                started = step_starts.get(step_key) if all(type(part) is int for part in step_key) else None
                _add_measurement(owner if owner is not None else unattached, data.get("usage"), audit, source, ts, started)
                if owner is not None:
                    touch(owner, ts)
            elif typ == "tool/call":
                cid = data.get("callId")
                if cid and cid in calls:
                    continue
                if not data.get("name"):
                    continue
                step = make_step(data["name"], data.get("arguments"), ts, header.get("cwd"), cid)
                step.update(start_observed=bool(ts),source_locator=locator)
                if native is not None:
                    step["native_turn_id"] = native
                (owner if owner is not None else unattached)["steps"].append(step)
                if cid:
                    calls[cid] = (step, owner)
            elif typ == "turn/end":
                if owner is not None:
                    owner.update(completed_at=ts, completion_evidence="turn/end", tool_history_status="complete")
                    if native in native_open and len(candidates) == 1:
                        owner["autonomy_boundary_status"] = "complete"
                    touch(owner,ts)
                native_open.discard(native)
                if owner is active or (active and native is not None and active.get("native_turn_id")==native):
                    active = None
    if not turns:
        count(audit, "no_human_input")
        return
    for turn in turns:
        close_turn(turn)
        if audit.get("malformed_rows",0) + audit.get("rows_without_time",0) != errors_before:
            turn.pop("autonomy_boundary_status", None)
    session = dict(session_id=header["id"], client="deepseek_dsh", source_path=str(label),
               workspace_path=header.get("cwd") or "", turns=turns, title=title,
               started_at=turns[0]["timestamp"], ended_at=max(t["ended_at"] for t in turns))
    if unattached["steps"]:
        session["unassigned_steps"] = unattached["steps"]
    if unattached["usage"]["is_observed"]:
        session.update(unallocated_usage=unattached["usage"],unallocated_usage_events=unattached.get("usage_events",[]))
    if unassigned_messages:
        session["unassigned_messages"] = unassigned_messages
    yield session


def _read_member(stream, label, audit, stack, *, path=None):
    magic = stream.read(4)
    stream.seek(0)
    if magic == MAGIC:
        if zstd is not None:
            stream = stack.enter_context(zstd.open(stream, "rb"))
        elif path and (binary := shutil.which("zstd")):
            proc = stack.enter_context(subprocess.Popen([binary, "-dqc", "--", str(path)],
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL))
            stack.callback(proc.stdout.close)
            stream = proc.stdout
        else:
            count(audit, "zstd_decoder_missing")
            return
    yield from _decode(stream, label, audit)


def read_discovered(path, audit):
    path = Path(path)
    audit.setdefault("claimed_paths", []).append(str(path))
    count(audit, "discovered_files")
    try:
        with ExitStack() as stack:
            f = stack.enter_context(path.open("rb"))
            magic = f.read(4)
            f.seek(0)
            if magic == b"PK\x03\x04":
                archive = stack.enter_context(ZipFile(f))
                members = sorted(n for n in archive.namelist() if n.endswith((".jsonl", ".jsonl.zstd", ".jsonl.zst")))
                if not members:
                    count(audit, "unsupported_format")
                for name in members:
                    with ExitStack() as inner:
                        stream = inner.enter_context(archive.open(name))
                        yield from _read_member(stream, str(path) + "!" + name, audit, inner)
            else:
                yield from _read_member(f, path, audit, stack, path=path)
    except READ_ERRORS as exc:
        audit.setdefault("read_errors", []).append({"path":str(path), "reason":type(exc).__name__})


def parse(home, audit):
    root = Path(home) / ".dsh" / "sessions"
    audit["available"] = root.is_dir()
    represented = set()
    for path in sorted(root.glob("**/session.v*.jsonl*")):
        if path.is_file():
            for session in read_discovered(path, audit):
                represented.add(session["session_id"])
                yield session
    projection_root = Path(home) / ".dsh" / "storages" / "session_projcache"
    for path in sorted(projection_root.glob("**/session-*.json")):
        audit.setdefault("claimed_paths", []).append(str(path))
        sid = path.stem.removeprefix("session-")
        if sid in represented or path.stem in represented:
            count(audit, "derived_projection_copies")
        else:
            audit.setdefault("unmatched_projection_indexes", []).append(str(path))
