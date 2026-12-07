"""Compose native stores, file-format discovery and explicit user-supplied locations."""
import importlib
import pkgutil
import sqlite3
import zipfile
from collections import Counter
from pathlib import Path

import parsers
from . import _discovery, codex

CORE = {"codex":".codex","claude_code":".claude","kimi_code":".kimi-code"}


def native_roots(home):
    return {home / name for name in (*CORE.values(), ".qclaw", ".openclaw", ".deepseek", ".dsh", ".gemini",
                                      ".copilot", ".qwen", ".qoder", ".workbuddy", ".workbuddy-ai", ".qwenworkcn",
                                      "Library/Application Support/QwenWorkCN",
                                      "Library/Application Support/Claude", "Library/Application Support/Claude-3p")}


def plugins():
    for item in sorted(pkgutil.iter_modules(parsers.__path__), key=lambda m:m.name):
        if not item.name.startswith("_") and item.name not in {"registry","common"}:
            module=importlib.import_module("parsers."+item.name)
            if (callable(getattr(module,"parse",None)) or
                (callable(getattr(module,"matches_discovered",None)) and callable(getattr(module,"read_discovered",None)))):
                yield item.name,module


def _is_within(path, roots):
    return any(path==p or path.is_relative_to(p) for p in roots)


def check_output(destination, roots):
    if _is_within(destination.resolve(), {p.resolve() for p in roots}):
        raise ValueError("Choose an output directory outside the client data directories")


def collect(home, extras, destination, *, env_roots=()):
    if destination.exists():
        if not destination.is_dir():
            raise ValueError("Output must be a directory")
        contents = [p.name for p in destination.iterdir()]
        if contents and not _discovery.managed_output(destination, contents):
            raise ValueError("Use an empty directory or a prior else human bench output for results")
    data,coverage=[],{}
    sources=list(plugins())
    guarded=native_roots(home)
    guarded.update(p for p in extras if p.is_dir())
    regular_export_dirs={home,home/"Desktop",home/"Documents",home/"Downloads"}
    for p in extras:
        if p.is_file() and p.parent not in regular_export_dirs and (p.suffix.lower() in _discovery.DB_SUFFIXES or
                p.parent.name.casefold() in {"sessions","chats","conversations","transcripts","threads"}):
            guarded.add(p.parent)
    check_output(destination,guarded)
    covered=set()
    for name,plug in sources:
        audit={}
        if callable(getattr(plug,"parse",None)):
            try:
                data.extend(plug.parse(home,audit))
                if extras and callable(getattr(plug, "parse_additional", None)):
                    data.extend(plug.parse_additional(extras, audit))
            except (OSError, sqlite3.Error) as exc:
                audit["native_read_failure"] = type(exc).__name__
        guarded.update(Path(p) for p in audit.get("protected_roots",[]))
        covered.update(Path(p) for p in audit.get("claimed_paths",[]))
        coverage[name]=audit
    for p in covered:
        if p.parent not in regular_export_dirs:
            guarded.add(p.parent)
    audit=coverage["discovery"]={"recognized":[],"unresolved":[],"decoder_counters":{}}
    paths,roots=_discovery.candidates(home,extras,covered,destination,audit,env_roots=env_roots)
    indexed_roots = [p for p in extras if p.is_dir() and (p/"CURRENT").is_file() and p.name.endswith(".leveldb")]
    if indexed_roots:
        from .desktop_sources import parse_indexed
        detail = {}
        data.extend(parse_indexed(indexed_roots,detail))
        covered.update(Path(p) for p in detail.get("claimed_paths",[]))
        audit["explicit_indexed_stores"] = detail
    for root in roots:
        detail={}
        data.extend(codex.parse_root(root,detail))
        if root not in regular_export_dirs:
            guarded.add(root)
        audit["recognized"].append({"path":str(root),"format":"embedded_codex","details":detail})
    # Files owned by a specialized source are never admitted through a weaker
    # role-only decoder, even when the specialist excluded them as machine events.
    nprobe=0
    for path in paths:
        codex_owned = (path.name in {"state_5.sqlite","thread_history_1.sqlite","external_agent_session_imports.json"}
                       and path.parent in roots)
        if codex_owned or path in covered:
            continue
        try:
            with path.open("rb") as stream:
                head=stream.read(16384)
            nprobe+=1
            force=_is_within(path,extras)
            format_name,records=_discovery.decode(path,head,[m for _,m in sources],audit["decoder_counters"],force)
        except (OSError,ValueError,TypeError,UnicodeError,sqlite3.Error,zipfile.BadZipFile,RecursionError,EOFError) as err:
            audit["unresolved"].append({"path":str(path),"reason":type(err).__name__})
            continue
        if format_name or records:
            dst = "unresolved" if format_name in ("oversize_candidate","unrecognized_message_store") else "recognized"
            audit[dst].append(dict(path=str(path),format=format_name,sessions=len(records)))
        elif force or (_discovery.HISTORY.search(path.name) or path.parent.name.lower() in
                       {"sessions","chats","conversations","transcripts"}) and path.suffix.lower() not in {".log",".zip"}:
            audit["unresolved"].append({"path":str(path),"reason":"unrecognized_or_metadata_only"})
        if records:
            dedicated = any(p.name.casefold() in {"sessions","chats","conversations","transcripts","chatlogs","threads"}
                            for p in path.parents if p != home)
            rel=path.relative_to(home).parts if path.is_relative_to(home) else ()
            app_data = (bool(rel) and (rel[0].startswith(".") or
                       rel[:2] in {("Library","Application Support"), ("Library","Containers"), ("Library","Group Containers"),
                                   ("AppData","Local"), ("AppData","Roaming")})) or _is_within(path, env_roots)
            personal_store = (dedicated and app_data) or (format_name == "role_sqlite" and app_data)
            if not (personal_store or force):
                for record in records:
                    generic = format_name in {"role_transcript","role_markdown","role_sqlite"} or (
                        format_name == "conversation_archive" and record.get("archive_role_only"))
                    if generic and not record.get("ownership_status"):
                        record.update(ownership_status="unverified", ownership_reason="role_structure_without_personal_store_provenance")
            if (dedicated or format_name in {"opencode","role_sqlite"}) and path.parent not in regular_export_dirs:
                guarded.add(path.parent)
            data.extend(records)
            if path.is_relative_to(home):
                rel=path.relative_to(home)
                if len(rel.parts)>1 and rel.parts[0].startswith("."):
                    guarded.add(home/rel.parts[0])
                if len(rel.parts)>3 and rel.parts[:2] in {("Library","Application Support"),("Library","Containers"),("Library","Group Containers")}:
                    guarded.add(home.joinpath(*rel.parts[:3]))
            # Protect non-export app data (including a relocated private store).
            for parent in path.parents:
                if parent.name.lower() in {"sessions","chats","conversations","transcripts"}:
                    guarded.add(parent)
                    break
    check_output(destination,guarded)
    audit["protected_roots"] = sorted(str(p) for p in guarded)
    audit.update(files_probed=nprobe, sources_by_format=dict(sorted(Counter(
        x["format"] for x in audit["recognized"]).items())),unresolved_candidates=len(audit["unresolved"]))
    return data,coverage
