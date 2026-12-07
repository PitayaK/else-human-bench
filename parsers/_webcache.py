"""Read JSON response bodies of conversation endpoints from Chromium simple-cache v5.

Inspect only an entry's short URL key before deciding to read its payload. The
response-header stream, cookies, history databases and browser logins aren't inputs.
"""
from pathlib import Path
from urllib.parse import urlsplit
import gzip
import io
import json
import re
import shutil
import struct
import subprocess
import threading
import zlib

from ._transcript import count

HEADER = 0xfcfb6d1ba7725c30
EOF = 0xf4fa6f45970d41d8
LIMIT = 256 * 1024 * 1024
ID = r"[0-9a-fA-F-]{36}"


def cache_dirs(home):
    bases = [home/"Library/Application Support",home/"Library/Caches",home/".cache",home/".config",
             home/"AppData/Local",home/"AppData/Roaming"]
    # Electron apps, Chromium vendor/product profiles and nested User Data profiles.
    dirs = set()
    for base in bases:
        if not base.is_dir():
            continue
        for top in base.iterdir():
            layouts = [top,top/"User Data"]
            if top.name.lower() in {"google","bravesoftware","microsoft","vivaldi","arc","operasoftware","opera software","yandex"}:
                layouts.extend(p for p in top.glob("*") if p.is_dir())
                layouts.extend(p/"User Data" for p in list(layouts))
            for root in layouts:
                locations = [root,root/"Default",*root.glob("Profile *")]
                for place in locations:
                    folder = place/"Cache/Cache_Data"
                    if folder.is_dir():
                        dirs.add(folder)
    return sorted(dirs)


def _route(key):
    match = re.search(rb"https?://[^\s\x00]+$",key)
    if not match:
        return None
    # Chromium's partitioned key may prepend a serialized origin and whitespace.
    try:
        url=urlsplit(match[0].decode('utf-8'))
    except (ValueError,UnicodeError):
        return None
    if url.hostname in ("claude.ai","www.claude.ai"):
        m = re.fullmatch(rf"/api/organizations/{ID}/chat_conversations/({ID})(?:/latest)?/?",url.path)
        if m:
            return "claude_chat",m[1]
        m=re.fullmatch(r"/v1/(?:code/)?sessions/([a-zA-Z0-9_-]+)/events",url.path)
        if m:
            return "claude_remote",m[1]
    if url.hostname in ("chatgpt.com","chat.openai.com"):
        m = re.fullmatch(rf"/(?:backend-api|backend-anon)/conversation/({ID})/?",url.path)
        if m:
            return "chatgpt",m[1]
        m=re.fullmatch(rf"/backend-api/conversations/({ID})(?:/messages)?/?",url.path)
        if m:
            return "chatgpt",m[1]
        if url.path=="/backend-api/conversations":
            return "chatgpt_index",""
        m=re.fullmatch(r"/backend-api/messaging/rooms/([a-zA-Z0-9_-]+)/messages",url.path)
        if m:
            return "chatgpt_room",m[1]
    return None


def matched_entries(home, audit):
    scans = cache_dirs(home)
    audit["cache_directories_inspected"] = len(scans)
    audit["protected_roots"] = [str(p) for p in scans]
    for folder in scans:
        for path in sorted(folder.glob("*_0")):
            try:
                with path.open("rb") as stream:
                    hdr = stream.read(24)
                    if len(hdr)!=24:
                        continue
                    magic,version,n,_,_ = struct.unpack("<QIIII",hdr)
                    if magic!=HEADER or version!=5 or n>65536:
                        continue
                    route = _route(stream.read(n))
                    if route:
                        yield path,*route,24+n
            except OSError:
                count(audit,"unreadable_cache_entries")


def _brotli_body(body, audit):
    # Brotli has no magic bytes. Only try it on an eligible endpoint returning a
    # non-JSON body. Node's standard library bounds decoder output before allocation.
    binary = shutil.which("node") or next(
        (p for p in ("/opt/homebrew/bin/node", "/usr/local/bin/node") if Path(p).is_file()), None)
    if not binary:
        count(audit,"opaque_binary_response_no_brotli_decoder")
        return None
    js=("const b=require('node:zlib').brotliDecompressSync(require('node:fs').readFileSync(0),"
        "{maxOutputLength:268435456});process.stdout.write(b)")
    result=subprocess.run([binary,"-e",js],input=body,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    if result.returncode:
        count(audit,"unsupported_binary_response_encoding")
        return None
    return result.stdout


def _zstd_stream(binary, body):
    # Feed the compressed source through a pipe. Reading stdout concurrently keeps
    # the decoded-size limit without spooling private inputs to an OS temp file.
    with subprocess.Popen([binary, "-dqc", "--memory=256MB"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        def feed():
            try:
                with proc.stdin:
                    proc.stdin.write(body)
            except BrokenPipeError:
                pass

        writer = threading.Thread(target=feed)
        writer.start()
        try:
            decoded = proc.stdout.read(LIMIT + 1)
            if len(decoded) > LIMIT:
                raise ValueError("oversize_decoded_stream")
            if proc.wait() != 0:
                raise ValueError("invalid_zstd_frame")
            return decoded
        finally:
            if proc.poll() is None:
                proc.kill()
            writer.join()


def response(path, offset, audit):
    try:
        with path.open("rb") as stream:
            size=stream.seek(0,2)
            stream.seek(-24,2)
            magic,flags,_,metadata_size,_ = struct.unpack("<QIIII",stream.read(24))
            if magic!=EOF:
                raise ValueError("missing_eof")
            length=size-offset-48-metadata_size-(32 if flags & 2 else 0)
            if length==0:
                count(audit,"empty_cached_response")
                return None
            if length<0 or length>LIMIT:
                raise ValueError("invalid_or_oversize_stream")
            stream.seek(offset)
            body=stream.read(length)
            end, flags, checksum,_,_ = struct.unpack("<QIIII",stream.read(24))
            if end!=EOF or (flags & 1 and zlib.crc32(body)!=checksum):
                raise ValueError("invalid_body_crc")
        if body.startswith(b"\x28\xb5\x2f\xfd"):
            try:
                from compression import zstd
            except ImportError:
                binary=shutil.which("zstd")
                if not binary:
                    count(audit,"missing_zstd_decoder")
                    return None
                # Never execute cache keys, models, commands, or response text.
                body = _zstd_stream(binary, body)
            else:
                try:
                    with zstd.open(io.BytesIO(body),"rb") as source:
                        body=source.read(LIMIT+1)
                except zstd.ZstdError as exc:
                    raise ValueError("invalid_zstd_frame") from exc
        elif body[:2]==b"\x1f\x8b":
            with gzip.GzipFile(fileobj=io.BytesIO(body)) as source:
                body=source.read(LIMIT+1)
        elif not body.lstrip().startswith((b"{",b"[")):
            body=_brotli_body(body,audit)
            if body is None:
                return None
        if len(body)>LIMIT:
            raise ValueError("oversize_decoded_stream")
        return json.loads(body)
    except (ValueError,OSError,UnicodeError,EOFError,struct.error) as exc:
        count(audit,"unreadable_response_"+type(exc).__name__)
        return None
