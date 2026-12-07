"""Locate native stores and transcript-like files without requiring a client name."""
import json
import os
import re
import sqlite3
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from . import _exports, _opencode, claude_code, codex, kimi_code
from ._local_sqlite import read_database
from ._transcript import rows

# These trees contain dependencies, generated outputs, system state or credentials.
# Explicit sources can point inside a normally omitted location.
SKIP = {".git",".svn","node_modules",".venv","venv","__pycache__",".cache",".npm",".nvm",".rustup",
        ".cargo",".ssh",".gnupg",".aws",".kube",".docker",".Trash",".DS_Store","Keychains","Keychain",
        "Mail","Messages","AddressBook","Calendars","Cookies","WebKit","GPUCache","Code Cache","Cache",
        "Caches","Crashpad","DerivedData","Service Worker","DawnGraphiteCache","DawnWebGPUCache",
        "IndexedDB","Local Storage","Session Storage","blob_storage","CacheStorage","extensions","skills",
        "Telemetry","telemetry","logs-crash","backups-tmp",".lark-cli",".supabase",".gitconfig",".codex-memory-backup","test","tests","fixtures","site-packages","dist","node_modules.asar","Pods",".next",".build"}
LIBRARY = {"Application Support","Containers","Group Containers"}
HISTORY = re.compile(r"chat|conversation|transcript|session|rollout|dialog|message|trajectory|history|交谈|聊天|会话|对话",re.I)
SECRETS = re.compile(r"credential|cookie|password|keychain|private.key|(^|[_.-])(oauth|auth|tokens?|secrets?|login)([_.-]|$)",re.I)
ASSET = {".png",".jpg",".jpeg",".gif",".mp4",".mov",".mp3",".wav",".pdf",".docx",".xlsx",".pptx",
         ".dmg",".exe",".binmodel",".ttf",".woff",".woff2",".py",".js",".map",".pyc",".so",".dylib"}
DATA_SUFFIXES = {".json",".jsonl",".ndjson",".db",".sqlite3",".sqlite",".vscdb",".store",".dsh",".zst",".zstd",".zip",".md",".log"}
DB_SUFFIXES = {".db",".sqlite3",".sqlite",".vscdb",".store"}
PRIVATE = ("credentials","secrets","keychain","safe-storage","auth","oauth","identity","ssh")
LIMIT = 128 * 1024 * 1024


REPOSITORY_OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"


def _evaluation_artifacts(folder, names, *, run_layout=False):
    """Recognize bench products without pruning a different application's semantic index."""
    if {"l2_episodes.jsonl", "l3_judgements.jsonl", "l2_manifest.json", "l3_manifest.json"}.intersection(names):
        return True
    if "score_report.json" in names:
        if run_layout or "anonymous_submission.json" in names or "profile_v1.md" in names:
            return True
        report = folder / "score_report.json"
        if not report.is_symlink():
            try:
                with report.open("rb") as stream:
                    summary = json.load(stream) if report.stat().st_size <= 4 * 1024**2 else None
                if isinstance(summary, dict) and {"checks", "dimensions", "coverage"} <= summary.keys():
                    return True
            except (OSError, ValueError):
                pass
    for name in names:
        if not (name.startswith(("semantic", "canary")) and name.endswith(".sqlite")):
            continue
        path = folder / name
        if path.is_symlink():
            continue
        try:
            with path.open("rb") as stream:
                if stream.read(16) != b"SQLite format 3\x00":
                    # An empty/damaged namesake cannot identify an entire directory.
                    if run_layout:
                        return True
                    continue
            db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
            try:
                columns = {row[1] for row in db.execute("PRAGMA table_info(entries)")}
                if {"stage_kind", "manifest_sha256", "prompt_sha256", "target_key", "payload_json"} <= columns:
                    return True
            finally:
                db.close()
        except (OSError, sqlite3.Error):
            continue
    return False


def output_mode(folder, files):
    if not {"manifest.json", "canonical_sessions.jsonl"} <= set(files):
        return None
    try:
        with (folder/"manifest.json").open("rb") as stream:
            meta = json.loads(stream.read(65536))
        if meta.get("project") == "else human bench":
            if (meta.get("pipeline_mode") == "l1-only" and meta.get("schema_version") == 2
                    and "canonical_sessions.jsonl" in meta.get("files", {})):
                return "l1-only"
            if "raw_telemetry.json" in files:
                return "full"
    except (ValueError, OSError, TypeError, AttributeError):
        pass
    return None


def managed_output(folder, files):
    return output_mode(folder, files) is not None


def candidates(home, extras, covered, destination, audit, *, env_roots=()):
    paths, roots, seen = set(), set(), set()
    errors = audit.setdefault("inaccessible", [])
    core = {home/".codex", home/".kimi-code"/"sessions", home/".claude"/"projects"}
    excluded = {destination, *core}
    skipped = Counter()
    shared_roots = {home, home / "Documents", home / "Desktop", home / "Downloads"}
    def unrelated_app(name):
        key=name.lower()
        return (key.startswith(("com.apple.","group.com.apple.","com.tencent.xinwechat")) or
                any(x in key for x in ("smartemail","outlook","whatsapp","telegram","password","keychain","wechat","lark.cli")))

    def scan(root, explicit, include_products=False):
        if not include_products and root.is_relative_to(REPOSITORY_OUTPUTS):
            skipped["repository_outputs"] += 1
            return
        if root.is_file():
            if root.name in {"state_5.sqlite","thread_history_1.sqlite"}:
                roots.add(root.parent)
                return
            if root.resolve() not in covered:
                paths.add(root)
            return
        if not root.is_dir():
            errors.append({"path":str(root),"reason":"missing_source"})
            return
        def onerror(err):
            errors.append({"path":str(err.filename),"reason":type(err).__name__})
        for directory, ds, files in os.walk(root,followlinks=False,onerror=onerror):
            folder=Path(directory)
            if not include_products:
                # Prune our output tree at its parent, before os.walk enters it.
                if folder == REPOSITORY_OUTPUTS.parent and "outputs" in ds:
                    ds.remove("outputs")
                    skipped["repository_outputs"] += 1
                if folder == REPOSITORY_OUTPUTS or (folder not in shared_roots and
                        (managed_output(folder, files) or _evaluation_artifacts(folder, files))):
                    ds.clear()
                    skipped["bench_artifacts"] += 1
                    continue
                # A run container can have no top-level manifest. A plain eval/
                # directory in an unrelated project is not enough to identify it.
                if (folder not in shared_roots and "eval" in ds and {"snapshot", "cache"}.intersection(ds)
                        and not (folder / "eval").is_symlink()):
                    try:
                        run_products = _evaluation_artifacts(folder / "eval", os.listdir(folder / "eval"), run_layout=True)
                    except OSError:
                        run_products = False
                    if run_products:
                        ds.clear()
                        skipped["run_container"] += 1
                        continue
            if folder in excluded:
                ds.clear()
                continue
            if folder==home/"Library" and not explicit:
                ds[:]=[d for d in ds if d in LIBRARY]
            if not explicit and folder.name in {"Containers","Group Containers","Application Support"}:
                ds[:]=[d for d in ds if not unrelated_app(d)]
            ds[:]=sorted(d for d in ds if d not in SKIP and d.lower() not in PRIVATE and
                         not d.endswith((".app",".bundle",".framework",".photoslibrary")) and
                         not (folder/d).is_symlink() and (folder/d) not in excluded)
            if (folder, explicit, include_products) in seen:
                continue
            seen.add((folder, explicit, include_products))
            if "state_5.sqlite" in files or "thread_history_1.sqlite" in files:
                roots.add(folder)
                ds[:]=[d for d in ds if d not in {"sessions","archived_sessions"}]
            for name in files:
                path=folder/name
                if not include_products:
                    if folder in shared_roots and _evaluation_artifacts(folder, (name,)):
                        continue
                    if name.startswith(("semantic", "canary")) and name.endswith(".sqlite"):
                        try:
                            if path.is_symlink() or not path.stat().st_size:
                                continue
                        except OSError:
                            continue
                ext=path.suffix.lower()
                context = any(HISTORY.search(part) for part in folder.parts[-2:])
                if ext in ASSET or name.endswith(("-shm","-wal","-journal")):
                    continue
                if not explicit and ext not in DATA_SUFFIXES and not (".jsonl." in name or HISTORY.search(name) or context):

                    continue
                if name.lower() in {".claude.json","config.json","settings.json","credentials.json","accounts.json","package-lock.json","tsconfig.json","package.json"} or SECRETS.search(name) or path in covered or path.is_symlink() or not path.is_file():
                    continue
                # Common SQLite application databases can have generic names such as app.db.
                interesting = HISTORY.search(name) or any(HISTORY.search(p) for p in folder.parts[-3:])
                if explicit or ext in {".jsonl",".ndjson",".dsh",*DB_SUFFIXES,".zip"} or interesting or context or ext==".json":
                    paths.add(path)
    scan(home, False)
    for root in env_roots:
        scan(root, True)
    for root in extras:
        scan(root, True, include_products=True)
    audit["skipped_bench_output_trees"] = dict(skipped)
    audit["scan_roots"] = [str(p) for p in (home,*extras,*env_roots)]
    audit["excluded_directory_names"] = sorted(SKIP)
    return sorted(paths), sorted(roots)


def tables(db):
    result={}
    # Use actual tables alone. Do not evaluate a view or a schema-provided expression.
    for row in db.execute("select name,sql from sqlite_master where type='table'"):
        name,sql=row
        if not re.fullmatch(r"[A-Za-z0-9_]+",name) or "virtual table" in (sql or "").lower():
            continue
        if name.lower() in {"session","sessions","chat","chats","conversation","conversations","messages","message","part"}:
            result[name.lower()]={r[1] for r in db.execute('pragma table_info("'+name+'")')}
    return result


def _hermes_local_sessions(db, schema):
    # Hermes shares one SQLite store across local CLI, messenger gateways and
    # background sessions. Do not infer the person who wrote a remote message
    # from possession of the database or from an explicit file import.
    if not ({"id", "source", "user_id", "started_at", "parent_session_id"} <= schema.get("sessions", set())
            and {"session_id", "role", "content", "timestamp", "tool_calls", "tool_call_id"}
            <= schema.get("messages", set())):
        return None
    local_sources = {"cli", "tui", "desktop"}
    cols = schema["sessions"]
    origin = "created_source" if "created_source" in cols else "source"
    chat = "NULLIF(chat_id, '') IS NOT NULL" if "chat_id" in cols else "0"
    query = f"""SELECT id, lower(source), lower({origin}), NULLIF(user_id, '') IS NOT NULL,
                       parent_session_id IS NOT NULL, {chat}
                  FROM sessions"""
    return {sid for sid, source, created, actor, child, chat_id in db.execute(query)
            if source in local_sources and (not created or created in local_sources)
            and not (actor or child or chat_id)}


def sql_sessions(db,schema,path,audit):
    if _opencode.matches(schema):
        yield from _opencode.sessions(db,path,audit)
        return
    for name in ("messages","message"):
        cols=schema.get(name,set())
        role=next((k for k in ("role","author_role","sender_role") if k in cols),None)
        body=next((k for k in ("content","text","body") if k in cols),None)
        sid=next((k for k in ("session_id","conversation_id","chat_id","thread_id") if k in cols),None)
        if not (role and body and sid):
            continue
        if not db.execute(f'SELECT 1 FROM "{name}" WHERE "{role}" IN (\'assistant\',\'model\',\'ai\') LIMIT 1').fetchone():
            continue
        stamp=next((k for k in ("timestamp","created_at","create_time","time") if k in cols),None)
        fields=[sid,role,body]+([stamp] if stamp else [])+(["id"] if "id" in cols else [])
        query='select '+','.join('"'+f+'"' for f in fields)+' from "'+name+'" order by '+','.join('"'+k+'"' for k in [sid,*([stamp] if stamp else []),*(["id"] if "id" in cols else [])])
        groups=defaultdict(list)
        for row in db.execute(query):
            content=row[body]
            if not isinstance(content,str):
                continue
            if content.lstrip().startswith(("[","{")):
                try:
                    content=json.loads(content)
                except ValueError:
                    pass
            groups[row[sid]].append(dict(role=row[role],content=content,timestamp=row[stamp] if stamp else None,
                                         id=row["id"] if "id" in cols else None))
        hermes_local = _hermes_local_sessions(db, schema)
        for key,messages in groups.items():
            for session in _exports.exports(dict(session_id=key,messages=messages),path,audit):
                if hermes_local is not None and key not in hermes_local:
                    session.update(ownership_status="unverified", ownership_reason="hermes_actor_not_established")
                yield session
        return


def _native_claude(head):
    return b'"sessionId"' in head and (b'"isSidechain"' in head or b'"parentUuid"' in head) and b'"type"' in head


def _codex_rollout_header(head):
    for line in head.splitlines()[:3]:
        if b'"session_meta"' not in line:
            continue
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            # The startup context can be longer than the probe. The dedicated
            # reader checks the complete header; both keys must be present.
            return bool(re.search(rb'"type"\s*:\s*"session_meta"', line)
                        and re.search(rb'"payload"\s*:\s*\{', line))
        if isinstance(row, dict) and row.get("type") == "session_meta" and isinstance(row.get("payload"), dict):
            return True
    return False


def _rollout(path,audit):
    try:
        m=codex._meta(path)
    except (KeyError, AttributeError) as error:
        raise ValueError("Invalid Codex rollout header") from error
    if not m or codex._source_class(m):
        return
    sid=m.get("id") or m.get("session_id")
    if not sid:
        return
    conv=codex._Conversation(m.get("cwd") or "",None)
    issues=Counter()
    codex._read_rollout(path,conv,issues)
    for k,v in issues.items():
        audit[k]=audit.get(k,0)+v
    turns=conv.build()
    if turns:
        session = dict(client="codex",session_id=sid,turns=turns,workspace_path=m.get("cwd"),source_path=str(path),source_format="rollout",
                   started_at=turns[0]["timestamp"],ended_at=max(t["ended_at"] for t in turns),
                   headless_exec=m.get("source")=="exec",forked_from_id=m.get("forked_from_id"),
                   unassigned_steps=conv.unassigned_steps,unassigned_messages=conv.unassigned_messages,
                   control_events=conv.controls)
        if conv.unattributed:
            session["unallocated_usage"] = codex._sum_usage(conv.unattributed)
            session["unallocated_usage_events"] = conv.unallocated_usage_events
        yield session


def decode(path,head,plugins,audit,forced):
    """Return (recognized protocol, sessions). The dispatcher never executes file contents."""
    for plug in plugins:
        match=getattr(plug,"matches_discovered",None)
        if match and match(path,head):
            return plug.__name__.split(".")[-1],list(plug.read_discovered(path,audit))
    ext=path.suffix.lower()
    if ext in {".md",".txt"} and (forced or HISTORY.search(str(path.name))):
        decoded = head.decode("utf-8-sig","replace")
        if any(_exports._ROLE_HEADING.fullmatch(line.strip()) for line in decoded.splitlines()):
            result = list(_exports.markdown_export(path,audit))
            if result:
                return "role_markdown",result
    if head.startswith(b"SQLite format 3\x00"):
        with read_database(path,audit) as db:
            schema=tables(db)
            if _opencode.matches(schema):
                return "opencode",list(_opencode.sessions(db,path,audit))
            if {"messages","message"}.intersection(schema):
                records=list(sql_sessions(db,schema,path,audit))
                return ("role_sqlite" if records else "unrecognized_message_store"),records
        return None,[]
    if ext==".zip" and zipfile.is_zipfile(path):
        results=[]; found=False
        with zipfile.ZipFile(path) as archive:
            for item in sorted(archive.infolist(),key=lambda i:i.filename):
                if not re.fullmatch(r"conversations(?:[-_][0-9]+)?\.json",Path(item.filename).name,re.I):
                    continue
                found=True
                if item.file_size>LIMIT:
                    audit.setdefault("oversize_archive_members",[]).append(str(path)+"!"+item.filename)
                    continue
                with archive.open(item) as stream:
                    obj=json.load(stream)
                    # Let richer matching native exports override generic schemas.
                    if any(isinstance(v,dict) and "chat_messages" in v for v in (obj if isinstance(obj,list) else [obj])):
                        from . import claude_chat
                        loader=getattr(claude_chat,"export_sessions",None)
                        if loader:
                            for entry in loader(obj,path,audit):
                                entry["archive_member"] = item.filename
                                results.append(entry)
                            continue
                        audit.setdefault("unsupported_archive_members",[]).append(str(path)+"!"+item.filename)
                    for entry in _exports.exports(obj,path,audit):
                        entry["archive_member"] = item.filename
                        entry["archive_role_only"] = entry.get("source_format") != "chatgpt_mapping"
                        results.append(entry)
        return ("conversation_archive" if found else None),results
    maybe_json=head.lstrip().startswith((b"{",b"["))
    if maybe_json and _codex_rollout_header(head):
        return "codex_rollout",list(_rollout(path,audit))
    if (ext in {".zst",".zstd"} and path.name.startswith("rollout-")):
        return "codex_rollout",list(_rollout(path,audit))
    if _native_claude(head):
        if "subagents" in path.parts or path.name.startswith("agent-"):
            return "background",[]
        result=claude_code._parse_file(path,audit,{},set())
        return "claude_jsonl",[result] if result else []
    if maybe_json and b'"protocol_version"' in head and (b'"turn.prompt"' in head or path.name=="wire.jsonl"):
        if path.parent.parent.name=="agents" and path.parent.name!="main":
            return "background",[]
        result=kimi_code._parse_wire(path.parent.parent.parent,path,audit)
        return "kimi_wire",[result] if result else []
    if not maybe_json:
        return None,[]
    # Do not read entire unrelated JSON documents. An explicit source is always probed.
    signatures=(b'"messages"',b'"mapping"',b'"conversations"',b'"role"',b'"author"')
    if not forced and not any(x in head for x in signatures) and not HISTORY.search(path.name):
        return None,[]
    if ext in (".jsonl",".ndjson") or ".jsonl." in path.name:
        value=list(_exports.jsonl_groups(rows(path,audit),path,audit))
    else:
        if path.stat().st_size>LIMIT:
            return "oversize_candidate",[]
        try:
            with path.open("rb") as stream:
                obj=json.load(stream)
        except json.JSONDecodeError as err:
            if err.msg!="Extra data":
                return None,[]
            value=list(_exports.jsonl_groups(rows(path,audit),path,audit))
        else:
            value=list(_exports.exports(obj,path,audit))
    return ("role_transcript" if value else None),value
