#!/usr/bin/env python3
"""Compare two L1 CLI snapshots without exporting prompts, replies or tool payloads."""
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.cli_diagnostics import RedactingArgumentParser, run_cli
from pipeline.redaction import redact_data, redact_text


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def native_tokens(session):
    rollup = session.get("usage") or {}
    if rollup.get("is_observed") and rollup.get("total_tokens") is not None:
        return rollup["total_tokens"]
    records = [t.get("usage") or {} for t in session["turns"]]
    records.append(session.get("unallocated_usage") or {})
    values = [x["total_tokens"] for x in records if x.get("is_observed") and x.get("total_tokens") is not None]
    return sum(values) if values else None


def summarize(session):
    turns, calls = [], defaultdict(list)

    def record_call(step, owner):
        if step.get("call_id"):
            calls[step["call_id"]].append(owner)

    for ordinal, turn in enumerate(session["turns"], 1):
        body = turn.get("assistant_text") or ""
        row = dict(ordinal=ordinal, message_id=turn.get("user_message_id"), turn_id=turn.get("native_turn_id"),
                   event_id=turn.get("event_id"), timestamp=turn.get("timestamp"),
                   user_sha256=digest(turn.get("user_text") or ""), assistant_chars=len(body),
                   assistant_sha256=digest(body), assistant_prefix_sha256=digest(body[:2000]),
                   has_answer_parts=bool(turn.get("answer_parts")), native_tokens=(turn.get("usage") or {}).get("total_tokens")
                   if (turn.get("usage") or {}).get("is_observed") else None)
        turns.append(row)
        for step in turn.get("steps", []):
            record_call(step, ordinal)
    for step in session.get("unassigned_steps", []):
        record_call(step, None)
    counts = dict(sessions=1, human_turns=len(turns), steps=session["total_steps"],
                  unassigned_steps=len(session.get("unassigned_steps", [])), tokens=native_tokens(session),
                  observed_assistant_turns=sum(t["assistant_chars"]>0 for t in turns),
                  assistant_chars=sum(t["assistant_chars"] for t in turns),
                  assistant_2000=sum(t["assistant_chars"] == 2000 for t in turns),
                  assistant_over_2000=sum(t["assistant_chars"] > 2000 for t in turns))
    return {"counts": counts, "turns": turns, "calls": calls}


class Snapshot:
    def __init__(self, path):
        self.path = path
        manifest = load_json(path / "manifest.json")
        self.schema = manifest.get("schema_version", 1)
        self.sessions = {}
        self.by_client = defaultdict(Counter)
        audit = load_json(path / "l1_audit.json")
        self.dedup = {(x["client"],x["session_id"]): x for x in audit["dedup_decisions"]}
        self.background = {(x["client"],x["session_id"]): x for x in audit["background_decisions"]}
        raw = load_json(path / "raw_telemetry.json")
        self.window = raw["window"]
        self.pricing_hash = manifest["files"]["pricing_catalog.json"]["sha256"]
        h = hashlib.sha256()
        with (path / "canonical_sessions.jsonl").open("rb") as stream:
            for line in stream:
                h.update(line)
                record = json.loads(line)
                key = record["client"], record["session_id"]
                if key in self.sessions:
                    raise ValueError(f"Duplicate canonical session {key!r}")
                s = summarize(record)
                self.sessions[key] = s
                self.by_client[key[0]].update({k:v for k,v in s["counts"].items() if v is not None})
        self.canonical_hash = h.hexdigest()
        if self.canonical_hash != manifest["files"]["canonical_sessions.jsonl"]["sha256"]:
            raise ValueError(f"Manifest mismatch for {path / 'canonical_sessions.jsonl'}")
        for client, group in self.by_client.items():
            native = raw["M1"]["token_usage"]["by_client"][client]["total_tokens"]
            if native is not None and native != group["tokens"]:
                raise ValueError(f"Session-native token totals disagree with M1 for {client}")
            group["tokens"] = native


def comparison(old, new):
    return {k: {"before":old.get(k), "after":new.get(k),
                "delta": (new[k]-old[k] if old.get(k) is not None and new.get(k) is not None else None)}
            for k in sorted(old.keys() | new.keys())}


def pair_turns(left, right):
    """Unambiguous one-to-one correspondence within a shared native conversation."""
    old = {r["ordinal"]: r for r in left}
    new = {r["ordinal"]: r for r in right}
    pairs = []
    for keys in (("message_id","timestamp"), ("turn_id","timestamp","user_sha256"),
                 ("timestamp","user_sha256"), ("message_id",)):
        indexes = []
        for group in (old,new):
            index = defaultdict(list)
            for ordinal, row in group.items():
                value = tuple(row.get(k) for k in keys)
                if all(value):
                    index[value].append(ordinal)
            indexes.append(index)
        ia, ib = indexes
        for key in sorted(ia.keys() & ib.keys()):
            if len(ia[key]) == len(ib[key]) == 1:
                a,b = old.pop(ia[key][0]),new.pop(ib[key][0])
                pairs.append((a,b))
    return pairs, list(old.values()), list(new.values())


def locator(turn):
    return {k:turn[k] for k in ("ordinal","message_id","turn_id","event_id","timestamp") if turn[k] is not None}


def event_changes(a,b):
    pairs, old, new = pair_turns(a["turns"],b["turns"])
    mapped = {l["ordinal"]:r["ordinal"] for l,r in pairs}
    events = defaultdict(list)
    if new:
        events["unpaired_v2_inputs"] = [locator(r) for r in new]
    if old:
        events["unpaired_v1_inputs"] = [locator(l) for l in old]
    for before, after in pairs:
        if (before["assistant_chars"] == 2000 and after["assistant_chars"] > 2000 and
                before["assistant_sha256"] == after["assistant_prefix_sha256"]):
            events["confirmed_longer_reply"].append({**locator(after), "chars_after":after["assistant_chars"]})
        if after["has_answer_parts"] and before["user_sha256"] != after["user_sha256"]:
            events["separated_human_and_quoted_text"].append(locator(after))
        if before["native_tokens"] != after["native_tokens"]:
            events["turn_usage_change"].append({**locator(after),"before":before["native_tokens"],
                                                "after":after["native_tokens"]})
    for label, own, other in (("v1_only_call_ids",a,b), ("v2_only_call_ids",b,a)):
        for cid in sorted(own["calls"].keys() - other["calls"].keys()):
            events[label].append({"call_id":cid,"owner_ordinals":own["calls"][cid]})
    for cid in sorted(a["calls"].keys() & b["calls"].keys()):
        oa,ob = a["calls"][cid],b["calls"][cid]
        if len(oa) != 1 or len(ob) != 1 or (oa[0] is not None and oa[0] not in mapped):
            continue
        if mapped.get(oa[0]) != ob[0]:
            events["changed_call_owner"].append({"call_id":cid,"old_ordinal":oa[0],"new_ordinal":ob[0]})
    return dict(events)


def explain_membership(key, old, new):
    if key not in new.sessions and key in new.background:
        d = new.background[key]
        return {"basis":"v2_machine_origin", "reason":d["reason"], "parent_client":d.get("parent_client"),
                "parent_session_id":d.get("parent_session_id"),"parent_event_id":d.get("parent_event_id"),
                "parent_call_id":d.get("parent_call_id"),"child_event_id":d.get("child_event_id"),
                "launch_delay_seconds":d.get("launch_delay_seconds"),"parent_outcome":d.get("parent_outcome"),
                "child_recorded_tokens":d.get("observed_child_tokens")}
    d0, d1 = old.dedup.get(key), new.dedup.get(key)
    if d0 or d1:
        return {"basis":"dedup_audit", "before":d0 and {"action":d0["action"],"evidence":d0["evidence"]},
                "after":d1 and {"action":d1["action"],"evidence":d1["evidence"]}}
    if key not in old.sessions and key in old.background:
        return {"basis":"previous_background_decision","reason":old.background[key]["reason"]}
    return {"basis":"no_direct_cross_version_mapping"}


def compare(old,new):
    if old.window != new.window or old.pricing_hash != new.pricing_hash:
        raise ValueError("Use identical time windows and pricing snapshots for the L1 comparison")
    clients = {k:comparison(old.by_client.get(k, {}),new.by_client.get(k, {}))
               for k in sorted(old.by_client.keys() | new.by_client.keys())}
    totals = []
    for snapshot in (old,new):
        total = Counter()
        for counts in snapshot.by_client.values():
            total.update({k:v for k,v in counts.items() if v is not None})
        if all(c.get("tokens") is None for c in snapshot.by_client.values()):
            total["tokens"] = None
        totals.append(total)
    details, event_counts = [], Counter()
    for key in sorted(old.sessions.keys() | new.sessions.keys()):
        a,b = old.sessions.get(key),new.sessions.get(key)
        if not (a and b):
            details.append(dict(client=key[0],session_id=key[1],state="added" if b else "removed",
                                counts=(a or b)["counts"],evidence=explain_membership(key,old,new),
                                event_ids=[locator(r) for r in (a or b)["turns"]]))
            continue
        counts = {k:v for k,v in comparison(a["counts"], b["counts"]).items() if v["before"] != v["after"]}
        events = event_changes(a,b)
        if counts or events:
            details.append(dict(client=key[0],session_id=key[1],state="changed",counts=counts,events=events))
            event_counts.update({k:len(v) for k,v in events.items()})
    return {"window":new.window, "pricing_sha256":new.pricing_hash,
            "canonical_sha256":{"before":old.canonical_hash,"after":new.canonical_hash},
            "schema":{"before":old.schema,"after":new.schema},"totals":comparison(*totals),
            "by_client":clients,"paired_session_event_counts":dict(sorted(event_counts.items())),
            "sessions_with_changes":details}


def markdown(report):
    header = report["schema"]
    lines = [f"# else human bench · L1 v{header['before']} 与 v{header['after']} 对照", "",
             "两个快照使用相同的统计窗口和价表。下表直接来自 CLI 输出，未记录的 token 以“未知”表示。", "",
             "|来源|会话数|真人轮|工具步骤|原生 token|有助手正文的轮次|助手正文字符数|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    def side(row,k):
        x=row.get(k,{})
        def fmt(v):
            return "未知" if v is None else f"{v:,}"
        return f"{fmt(x.get('before'))} → {fmt(x.get('after'))}"
    for name,row in [*report["by_client"].items(),("合计",report["totals"])]:
        lines.append("|"+"|".join([name,*[side(row,k) for k in ("sessions","human_turns","steps","tokens",
                                                                "observed_assistant_turns","assistant_chars")]])+"|")
    counts = report["paired_session_event_counts"]
    lines.extend(["", "## 可核对的事件差异", "",
        f"- 在可一一对应的同一会话同一轮中，{counts.get('confirmed_longer_reply',0):,} 条新版助手回复严格包含旧版完整的 2,000 字符前缀，并保留了后文。",
        f"- {counts.get('separated_human_and_quoted_text',0):,} 个对应轮次同时出现了结构化问答或引文证据与人类正文字段变化。",
        f"- {counts.get('changed_call_owner',0):,} 个两版均唯一可定位的原生调用 ID 发生轮次归属变化，含转入会话级未归属的调用。变更本身不等于原始客户端已证实每一处新增归属。",
        f"- 在两版均存在的会话中，旧版 {counts.get('unpaired_v1_inputs',0):,} 个输入和新版 {counts.get('unpaired_v2_inputs',0):,} 个输入没有得到可靠的一一映射。JSON 保存轮次定位供进一步核查。"])
    member = [s for s in report["sessions_with_changes"] if s["state"] != "changed"]
    removed_children = [s for s in member if s["state"] == "removed" and
                        s["evidence"]["basis"] == "v2_machine_origin" and s["evidence"].get("parent_event_id")]
    for client in sorted({s["client"] for s in removed_children}):
        children = [s for s in removed_children if s["client"] == client]
        sums = {k:sum(s["counts"].get(k) or 0 for s in children) for k in ("human_turns","steps")}
        amounts = [s["evidence"]["child_recorded_tokens"] for s in children
                   if s["evidence"].get("child_recorded_tokens") is not None]
        billing = f"。其中 {len(amounts)} 个子调用有原生用量，合计 {sum(amounts):,} token" if amounts else ""
        lines.append(f"- {client} 有 {len(children)} 个原先计入真人的独立会话对应到父调用，旧版共计 "
                     f"{sums['human_turns']} 个真人轮、{sums['steps']} 个步骤{billing}。"
                     "新版保留子执行链路和已观察用量，单列未核清是否已经包含在父账单的用量。")
    if member:
        lines.extend(["", "## 会话进出", "", "|客户端|会话 ID|变化|轮数|可核实的记录|","|---|---|---|---:|---|"])
    for s in member:
        e = s["evidence"]
        if e["basis"] == "v2_machine_origin":
            why = f"机器派单，父会话 {e['parent_session_id']}" if e.get("parent_session_id") else str(e["reason"])
        elif e["basis"] == "dedup_audit":
            why = json.dumps(e, ensure_ascii=False, sort_keys=True)
        elif e["basis"] == "previous_background_decision":
            why = "旧版后台筛选记录为 " + e["reason"]
        else:
            why = "当前审计中无可直接对应的原因"
        lines.append(f"|{s['client']}|{s['session_id']}|{'新增' if s['state']=='added' else '移出'}|{s['counts']['human_turns']}|{why}|")
    if report.get("source_record_reviews"):
        lines.extend(["", "## 原始记录复核", ""])
        for finding in report["source_record_reviews"]:
            lines.append(f"- {finding['client']} / {finding['session_id']}。{finding['finding']}")
    lines.extend(["","逐来源、逐会话数值及输入、调用定位见同目录 JSON。正文总量还受归属修订、分支拆分等影响，文字增加与已核实的长度恢复分开列示。",""])
    return "\n".join(lines)


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = RedactingArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-reviews", type=Path,
                        help="Optional JSON list of investigator-checked native-source findings and their event locators")
    args = parser.parse_args()
    target = args.output.resolve()
    if any(target.is_relative_to(p.resolve()) for p in (args.before,args.after)):
        parser.error("Comparison output must be outside both input snapshots")
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    report = compare(Snapshot(args.before),Snapshot(args.after))
    if args.source_reviews:
        changes = {(r["client"],r["session_id"]) for r in report["sessions_with_changes"]}
        reviews = load_json(args.source_reviews)
        if not isinstance(reviews, list):
            parser.error("Source reviews must be a list")
        for r in reviews:
            if not (isinstance(r,dict) and (r.get("client"),r.get("session_id")) in changes
                    and r.get("finding") and r.get("event_locators")):
                parser.error("Each source review must identify a changed session, finding and native locators")
        report["source_record_reviews"] = reviews
    report = redact_data(report)
    save(target/"l1_comparison.json",json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    save(target/"l1_comparison.md",markdown(report))
    print(redact_text(str(target/"l1_comparison.md")))


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
