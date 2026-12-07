"""Origin-scoped Chromium chat stores. Skip browser history, cookies and account stores."""
import hashlib
import json
import re
from pathlib import Path
from collections import defaultdict

from ._indexeddb import read_stores
from ._transcript import add_text, close_turn, touch, utc
from .common import make_turn

ORIGIN = re.compile(r"^https_(chatgpt\.com|chat\.openai\.com|claude\.ai|www\.doubao\.com|www\.perplexity\.ai|chat\.deepseek\.com|chat\.qwen\.ai|www\.kimi\.com|yuanbao\.tencent\.com|manus\.im)_\d+\.indexeddb\.leveldb$")
DOUBAO_KEYS = {"samantha-web-chat-message-store","samantha-web-chat-feed-store"}


def browser_folders(home):
    locations = (home/"Library/Application Support",home/".config",home/"AppData/Local",home/"AppData/Roaming")
    folders = set()
    for location in locations:
        if not location.is_dir():
            continue
        # Profile shape varies across Chromium builds. Only the dedicated chat web
        # origins are candidates; no cross-origin browser databases are opened.
        for pattern in ("*/IndexedDB/*.indexeddb.leveldb","*/*/IndexedDB/*.indexeddb.leveldb",
                        "*/*/*/IndexedDB/*.indexeddb.leveldb","*/*/*/*/IndexedDB/*.indexeddb.leveldb"):
            for p in location.glob(pattern):
                if ORIGIN.fullmatch(p.name):
                    folders.add(p)
    return folders


def _date(value):
    if isinstance(value,str) and value.isdecimal():
        value=int(value)
    return utc(value)


def _doubao(values, path, audit):
    rows, local, titles = {}, [], {}
    for _, obj in values:
        state = obj.get("state") if isinstance(obj,dict) else None
        if not isinstance(state,dict):
            continue
        for cid, entry in (state.get("conversationMap") or {}).items():
            if isinstance(entry,dict):
                titles[str(cid)] = entry.get("name")
        for key, target in (("messageMap",rows),("localMessageMap",local)):
            for bucket in (state.get(key) or {}).values():
                if not isinstance(bucket,dict):
                    continue
                for record in bucket.values():
                    if not isinstance(record,dict) or record.get("user_type") not in (1,2):
                        continue
                    if key=="messageMap":
                        mid, cid = record.get("message_id"), record.get("conversation_id")
                        if mid and cid:
                            rows[str(cid),str(mid)]=record
                    elif (record.get("local") or {}).get("status") == "SentInLocalConversation" and record.get("user_type")==1:
                        local.append(record)
    mapping = {str(r["local_message_id"]):cid for (cid,_),r in rows.items() if r.get("local_message_id")}
    local_to_remote = {r["local_conversation_id"]:mapping[str(r["local_message_id"])] for r in local
                       if str(r.get("local_message_id")) in mapping and r.get("local_conversation_id")}
    dup = 0
    for r in local:
        lid = str(r.get("local_message_id") or "")
        if lid in mapping:
            dup += 1
            continue
        cid = local_to_remote.get(r.get("local_conversation_id")) or r.get("conversation_id") or r.get("local_conversation_id")
        if cid and lid:
            rows[str(cid),"local:"+lid]=r
    audit.update(remote_and_local_rows_after_id_dedup=len(rows), local_echo_rows_removed=dup, native_header_count=len(titles))
    by_session = defaultdict(list)
    for (cid, mid), r in rows.items():
        by_session[cid].append((r,mid))
    for cid, records in sorted(by_session.items()):
        turns, undated = [], []
        for r,mid in sorted(records,key=lambda pair:(_date(pair[0].get("create_time")) or "",pair[1])):
            ts = _date(r.get("create_time"))
            content = r.get("content_obj")
            text = content.get("text") if isinstance(content,dict) else ""
            text = text if isinstance(text,str) else ""
            group = turns if ts else undated
            if r["user_type"]==1:
                files, images = [], 0
                for a in r.get("attachments") or []:
                    if isinstance(a,dict):
                        name = a.get("name") or a.get("path")
                        if isinstance(name,str) and name:
                            files.append(name)
                        images += str(a.get("type") or "").startswith("image")
                if not text.strip() and not files and not images:
                    audit["empty_human_payloads"] = audit.get("empty_human_payloads",0)+1
                    continue
                turn = make_turn(ts,text)
                turn.update(user_message_id=mid, attached_files=files, image_count=images)
                group.append(turn)
            elif ts and turns:
                add_text(turns[-1],text,ts,mid)
                touch(turns[-1],ts)
        for group in (turns,undated):
            if not group:
                continue
            for t in group:
                if t["timestamp"]:
                    close_turn(t)
            yield dict(session_id=cid, client="doubao_web", workspace_path="", title=titles.get(cid),
                       source_format="doubao_message_store", source_path=str(path), turns=group,
                       time_status="dated" if group is turns else "undated",
                       started_at=group[0]["timestamp"], ended_at=group[-1].get("ended_at"))


def _perplexity(values, path, audit):
    grouped = defaultdict(dict)
    for _, results in values:
        if not isinstance(results,list):
            continue
        for r in results:
            if not isinstance(r,dict) or not r.get("backend_uuid") or r.get("prompt_source")!="user":
                continue
            if not isinstance(r.get("query_str"),str) or not r["query_str"].strip():
                continue
            thread = str(r.get("thread_url_slug") or r.get("context_uuid") or r["backend_uuid"])
            grouped[thread][str(r["backend_uuid"])] = r
    for thread, entries in sorted(grouped.items()):
        turns = []
        for mid,r in sorted(entries.items(),key=lambda item:(str(item[1].get("entry_created_datetime") or ""),item[0])):
            stamp = _date(r.get("entry_created_datetime"))
            t = make_turn(stamp,r["query_str"],r.get("display_model"))
            t["user_message_id"] = mid
            try:
                steps = json.loads(r.get("text") or "[]")
            except (ValueError,TypeError):
                steps = []
            for step in steps if isinstance(steps,list) else ():
                if isinstance(step,dict) and step.get("step_type")=="FINAL" and isinstance(step.get("content"),dict):
                    add_text(t,step["content"].get("answer"))
            turns.append(t)
        sid = "pplx-"+hashlib.sha256(thread.encode()).hexdigest()
        # A locally viewed public thread has user messages, but the cached payload
        # doesn't establish that the computer's user authored them.
        yield dict(session_id=sid, client="perplexity_web", workspace_path="",
                   turns=turns, title=next(iter(entries.values())).get("thread_title"),
                   source_path=str(path), source_format="perplexity_query_cache", ownership_status="unverified",
                   time_status="dated" if all(t["timestamp"] for t in turns) else "undated",
                   started_at=turns[0]["timestamp"],ended_at=turns[-1]["timestamp"])


def parse_folder(folder, audit):
    origin = ORIGIN.fullmatch(folder.name)[1]
    if origin=="www.doubao.com":
        values = read_stores(folder,{"store"},audit,key_filter=lambda _,key:key in DOUBAO_KEYS)
        sessions = list(_doubao(values,folder,audit))
        audit["status"]="recognized_message_store"
    elif origin=="www.perplexity.ai":
        values = read_stores(folder,{"keyval"},audit,key_filter=lambda _,key:"pplx-query-cache" in key and "all_results" in key)
        sessions = list(_perplexity(values,folder,audit))
        audit["status"]="public_cache_authorship_unverified"
    else:
        # Read store metadata only for unknown browser value formats. Web origins
        # with no committed records and populated stores are different findings.
        list(read_stores(folder,set(),audit))
        sessions = []
        audit["status"] = "unrecognized_browser_storage" if audit.get("records_in_other_object_stores") else "empty_browser_store"
    audit["session_records"] = len(sessions)
    return sessions
