"""OpenCode relational transcript protocol, including embedded hosts with a relocated data home."""
import json
from bisect import bisect_left, bisect_right
from collections import defaultdict

from ._transcript import add_text, add_usage, close_turn, count, utc, touch
from .common import make_step, make_turn, finish_step, usage


def matches(tables):
    return ({"id","time_created","parent_id","directory"} <= tables.get("session",set())
            and {"id","session_id","data"} <= tables.get("message",set())
            and {"id","message_id","data"} <= tables.get("part",set()))


def _tokens(tokens):
    if not isinstance(tokens,dict):
        return None
    cache=tokens.get("cache") or {}
    counts=[tokens.get("input"),cache.get("read"),cache.get("write"),tokens.get("output")]
    total=tokens.get("total")
    reasoning=tokens.get("reasoning",0)
    if all(isinstance(n,int) and n>=0 for n in [*counts,reasoning]):
        if total == sum(counts)+reasoning or total is None:
            return usage(*counts[:3],counts[3]+reasoning)
        if total == sum(counts):
            return usage(*counts)
    return usage(None,None,None,None,total,False) if isinstance(total,int) and total>=0 else None


def _measurements(message, parts, *, flash):
    # In QwenWork's Flash engine, step-finish receipts are model calls; the
    # enclosing assistant message may repeat the last call's tokens.
    finishes = [part for part in parts if part.get("type") == "step-finish"] if flash else []
    exact_calls = [value for part in finishes if (value := _tokens(part.get("tokens"))) is not None]
    if exact_calls:
        for value in exact_calls:
            yield value, True
        return
    value = _tokens(message.get("tokens"))
    if value is not None:
        yield value, not flash


def _flash_remainder(header, turns, audit):
    # The session counters cover the entire native engine session. Subtract
    # observed requests first, and never price the remainder at the last model.
    keys = ("tokens_input", "tokens_cache_read", "tokens_cache_write", "tokens_output", "tokens_reasoning")
    if not all(k in header.keys() and type(header[k]) is int and header[k] >= 0 for k in keys):
        return None
    inp, read, write, out, reasoning = (header[k] for k in keys)
    total = inp + read + write + out + reasoning
    observed = [t["usage"] for t in turns if t["usage"]["is_observed"]]
    missing = total - sum(u["total_tokens"] for u in observed)
    if missing <= 0:
        if missing < 0:
            count(audit, "flash_rollups_smaller_than_requests")
        return None
    count(audit, "flash_unallocated_usage_sessions")
    if all(u["is_exact_split"] for u in observed):
        fields = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")
        remainder = [n - sum(u[k] for u in observed) for k,n in zip(fields, (inp, read, write, out+reasoning))]
        if min(remainder) >= 0:
            return usage(*remainder)
    return usage(None, None, None, None, missing, False)


def _bind_prompt_runs(owners, user_times, replies, declarations, audit):
    """A native prompt execution has one terminal reply after its tool-call continuations."""
    submitted = sorted((stamp, uid) for uid,stamp in user_times.items() if stamp)
    times = [stamp for stamp,_ in submitted]
    competing = set()
    for uid, rows in replies.items():
        start = user_times.get(uid)
        if not start:
            continue
        end = max((r["end"] or r["start"] or start for r in rows), default=start)
        for _, other in submitted[bisect_left(times,start):bisect_right(times,end)]:
            if other != uid:
                competing.update((uid,other))
    for uid, turn in owners.items():
        rows = replies.get(uid, [])
        if uid in competing or not rows:
            continue
        last = turn["timestamp"]
        for index,r in enumerate(rows):
            expected = {"stop","length"} if index == len(rows)-1 else {"tool-calls"}
            if (not isinstance(r["finish"],str) or r["finish"] not in expected or r["start_parts"] != 1 or r["finishes"] != [r["finish"]]
                or not r["start"] or not r["end"] or r["start"] < last or r["end"] < r["start"]
                or not r["valid_parts"] or bool(r["calls"]) != (r["finish"] == "tool-calls")):
                break
            last = r["end"]
        else:
            run = "opencode-prompt:" + uid
            boundary = {"id":run, "basis":"opencode_prompt_response_lifecycle",
                        "input_id":uid, "terminal_id":rows[-1]["id"]}
            turn["run_boundary"] = boundary
            for row in rows:
                for step in row["calls"]:
                    cid = step.get("call_id")
                    if isinstance(cid,str) and cid and len(declarations[cid]) == 1:
                        step["run_boundary"] = {**boundary, "assistant_id":row["id"]}
                    elif isinstance(cid,str) and len(declarations[cid]) > 1:
                        step["run_boundary_conflict"] = True
            count(audit,"verified_opencode_prompt_runs")


def sessions(db,path,audit, *, client="opencode"):
    flash = client == "qwen_work"
    parents = {r[0] for r in db.execute("SELECT DISTINCT parent_id FROM session WHERE parent_id IS NOT NULL")} if flash else set()
    for session in db.execute("select * from session order by id"):
        if session["parent_id"]:
            count(audit,"opencode_child_sessions_excluded")
            continue
        sid=session["id"]
        turns,owners=[],{}
        user_times, replies = {}, defaultdict(list)
        declarations = defaultdict(set)
        valid_records = True
        all_usage_owned = sid not in parents
        parts={}
        for row in db.execute("select p.* from part p join message m on m.id=p.message_id where m.session_id=? order by p.id",(sid,)):
            try:
                part=json.loads(row["data"])
            except (ValueError,TypeError):
                count(audit,"invalid_opencode_parts")
                valid_records = False
                continue
            if isinstance(part,dict):
                part["_row_id"] = row["id"]
                part["_source_matches"] = (("session_id" not in row.keys() or row["session_id"] == sid)
                                            and part.get("sessionID",sid) == sid
                                            and part.get("messageID",row["message_id"]) == row["message_id"])
                if part.get("type")=="tool" and isinstance(part.get("callID"),str):
                    declarations[part["callID"]].add((row["message_id"],row["id"]))
                parts.setdefault(row["message_id"],[]).append(part)
            else:
                valid_records = False
        for row in db.execute("select * from message where session_id=? order by time_created,id",(sid,)):
            try:
                message=json.loads(row["data"])
            except (ValueError,TypeError):
                count(audit,"invalid_opencode_messages")
                valid_records = False
                continue
            if not isinstance(message,dict):
                valid_records = False
                continue
            mid=row["id"]
            when=utc((message.get("time") or {}).get("created") or row["time_created"])
            if message.get("role") == "user":
                user_times[mid] = when
                if not when or message.get("sessionID",sid) != sid or message.get("id",mid) != mid:
                    valid_records = False
                human=[p for p in parts.get(mid,[]) if not (p.get("synthetic") or p.get("ignored"))]
                text="\n".join(p["text"] for p in human if p.get("type")=="text" and isinstance(p.get("text"),str))
                files=[p for p in human if p.get("type")=="file"]
                if (not text.strip() and not files) or not when:
                    all_usage_owned = False
                    continue
                model=message.get("model") or {}
                t=make_turn(when,text,model.get("modelID") if isinstance(model,dict) else None)
                t.update(user_message_id=mid,image_count=sum(str(p.get("mime","")).startswith("image/") for p in files),
                         attached_files=[p["filename"] for p in files if isinstance(p.get("filename"),str)])
                if client=="opencode":
                    t["source_locator"]={"path":str(path),"table":"message","id":mid}
                turns.append(t)
                owners[mid]=t
            elif message.get("role") == "assistant":
                parent = message.get("parentID")
                if not isinstance(parent,str):
                    valid_records = False
                    all_usage_owned = False
                    continue
                body = parts.get(mid, [])
                edge = dict(id=mid,start=when,end=utc((message.get("time") or {}).get("completed")),
                            finish=message.get("finish"),calls=[],
                            start_parts=sum(p.get("type")=="step-start" for p in body),
                            finishes=[p.get("reason") for p in body if p.get("type")=="step-finish"],
                            valid_parts=all(p["_source_matches"] for p in body)
                                and message.get("sessionID",sid)==sid and message.get("id",mid)==mid)
                replies[parent].append(edge)
                if parent not in owners:
                    all_usage_owned = False
                    continue
                t=owners[parent]
                t["model_name"]=message.get("modelID") or t["model_name"]
                for receipt, single_request in _measurements(message, parts.get(mid, []), flash=flash):
                    native_model = message.get("modelID")
                    event = dict(receipt, model_name=native_model if isinstance(native_model, str) and native_model else None,
                                 timestamp=when, is_single_request=single_request)
                    if isinstance(message.get("providerID"), str):
                        event["model_provider"] = message["providerID"]
                    t.setdefault("usage_events", []).append(event)
                    if receipt["is_exact_split"] and (t["usage"]["is_exact_split"] or not t["usage"]["is_observed"]):
                        add_usage(t["usage"],receipt)
                    else:
                        t["usage"]=usage(None,None,None,None,t["usage"]["total_tokens"]+receipt["total_tokens"],False)
                for part in parts.get(mid,[]):
                    if part.get("type")=="text":
                        add_text(t,part.get("text"),when,mid,message["parentID"])
                    elif part.get("type")=="tool":
                        state=part.get("state") or {}
                        times=state.get("time") or {}
                        name=part.get("tool") or "unknown"
                        step=make_step(name.removeprefix("hub_"),state.get("input",{}),utc(times.get("start")) if flash else utc(times.get("start")) or when or t["timestamp"],session["directory"],part.get("callID"))
                        step.update(tool_name=name, start_observed=bool(utc(times.get("start"))))
                        if not flash:
                            step["source_locator"] = {"path":str(path),"table":"part","id":part["_row_id"]}
                            step["native_run_source_session_id"] = sid
                            edge["calls"].append(step)
                        if state.get("status") in ("completed","error"):
                            finish_step(step,state.get("output",state.get("error")),failed=state["status"]=="error")
                            if not flash:
                                step["result_locator"] = step["source_locator"].copy()
                        step["ended_at"]=utc(times.get("end"))
                        t["steps"].append(step)
                        touch(t,step["ended_at"])
                completed = utc((message.get("time") or {}).get("completed"))
                if completed and message.get("finish") in {"stop","length"}:
                    t.update(completed_at=completed,completion_evidence="assistant_finish")
                touch(t,completed or when)
        if turns:
            if client == "opencode" and valid_records:
                _bind_prompt_runs(owners,user_times,replies,declarations,audit)
            remainder = _flash_remainder(session, turns, audit) if flash and all_usage_owned else None
            for t in turns:
                close_turn(t)
            yield dict(**({"unallocated_usage": remainder} if remainder else {}),client=client,session_id=sid,workspace_path=session["directory"],title=session["title"] if "title" in session.keys() else None,
                       started_at=turns[0]["timestamp"],ended_at=max(t["ended_at"] for t in turns),turns=turns,source_path=str(path),
                       **({"run_step_requires_native_id":True} if client=="opencode" else {}))
