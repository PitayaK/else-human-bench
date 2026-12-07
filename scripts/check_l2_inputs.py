#!/usr/bin/env python3
"""Read the published L1 snapshot through the branch API and audit L2 input coverage."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.cli_diagnostics import RedactingArgumentParser, run_cli
from pipeline.context import branch_context
from pipeline.redaction import redact_data


def input_kind(turn):
    if turn.get("user_text_status") == "metadata_only":
        return "metadata_only"
    if (turn.get("user_text") or "").strip():
        return "human_text"
    if turn.get("answer_parts"):
        return "structured_submission"
    if (turn.get("image_count") or turn.get("attached_files") or
            turn.get("document_count") or turn.get("attachment_count")):
        return "attachments_only"
    return "content_unknown"


def audit(folder):
    manifest_path = folder / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 2:
        raise ValueError("Expected a v2 L1 snapshot")
    sessions, digest = [], hashlib.sha256()
    with (folder/"canonical_sessions.jsonl").open("rb") as stream:
        for line in stream:
            digest.update(line)
            sessions.append(json.loads(line))
    if digest.hexdigest() != manifest["files"]["canonical_sessions.jsonl"]["sha256"]:
        raise ValueError("Canonical session digest does not match the published manifest")

    counts, clients = Counter(), defaultdict(Counter)
    counted, failures = set(), []
    for session in sessions:
        client, sid = session["client"], session["session_id"]
        for turn in session["turns"]:
            event = turn["event_id"]
            counts["human_turns"] += 1
            kind = input_kind(turn)
            counts[kind] += 1
            clients[client][kind] += 1
            if event in counted:
                failures.append({"client":client, "event_id":event, "problem":"duplicate_counting_owner"})
            counted.add(event)
            try:
                path = branch_context(sessions,client,sid,event,include_execution_evidence=True)
                route = [row["event_id"] for row in path]
                if not route or route[-1] != event or len(route) != len(set(route)):
                    raise ValueError("invalid_path")
                if path[-1].get("user_text") != turn.get("user_text"):
                    raise ValueError("subject_mismatch")
            except (KeyError, ValueError, StopIteration, IndexError) as exc:
                failures.append({"client":client, "event_id":event, "problem":type(exc).__name__})
                continue
            counts["retrievable_subjects"] += 1
            clients[client]["retrievable_subjects"] += 1
            limited = any(row.get("context_status") == "unresolved_parent" or
                          row.get("parent_status") in {"unknown","ambiguous","unresolved"} for row in path)
            alternatives = any(row.get("reply_path_status") == "ambiguous" for row in path)
            recovered = any(row.get("context_before_messages") for row in path)
            run_level = any(any(m.get("attribution") == "run_level_unassigned"
                                for m in row.get("context_before_messages", ())) for row in path)
            target_steps = path[-1].get("steps", ())
            exec_steps = sum(st.get("outcome") in {"success", "error"} for st in target_steps)
            ui_steps = sum(st.get("receipt_visibility") == "ui_confirmed" for st in target_steps)
            gates = len(path[-1].get("human_gates", ()))
            for group in (counts,clients[client]):
                group["paths_with_unresolved_parent"] += limited
                group["paths_with_reply_alternatives"] += alternatives
                group["paths_with_recovered_earlier_messages"] += recovered
                group["paths_with_run_level_unassigned_messages"] += run_level
                group["steps_with_execution_evidence"] += exec_steps
                group["steps_with_ui_confirmed_visibility"] += ui_steps
                group["human_gates_visible"] += gates
    if manifest_bytes != manifest_path.read_bytes():
        raise ValueError("Snapshot changed during input audit")
    if not counted:
        failures.append({"problem":"no_counting_subjects"})
    readable = counts["human_text"] + counts["structured_submission"]
    return {"manifest_sha256":hashlib.sha256(manifest_bytes).hexdigest(), "mechanically_ready":not failures,
            "ready_to_begin_l2":not failures and readable > 0, "readable_submissions":readable,
            "sessions_checked": len(sessions), "counts":dict(counts),
            "by_client":{k:dict(v) for k,v in sorted(clients.items())}, "failures":failures,
            "scope":"Reads each unique counting subject and its recorded branch. Unreadable inputs and unresolved history retain their own coverage status."}


def main():
    parser = RedactingArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    report = redact_data(audit(args.snapshot))
    data = json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2) + "\n"
    if args.output:
        if args.output.resolve().is_relative_to(args.snapshot.resolve()):
            parser.error("Write the inspection receipt outside the published snapshot")
        args.output.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=args.output.parent,delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(data)
                f.close()
                os.replace(tmp,args.output)
            finally:
                tmp.unlink(missing_ok=True)
    else:
        sys.stdout.write(data)
    return 0 if report["ready_to_begin_l2"] else 1


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
