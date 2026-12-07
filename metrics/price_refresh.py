"""Price catalog I/O and explicit legacy OpenRouter catalog compatibility."""
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from metrics.model_prices import CATALOG_PATH, PriceCatalog
from pipeline.file_lock import exclusive_lock
from scripts.build_openrouter_snapshot import SOURCE, build_bytes


MAX_BYTES = 32 * 1024 * 1024


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _fetch(conditional):
    headers = {"Accept": "application/json", "Accept-Encoding": "identity",
               "User-Agent": "else-human-bench/prices", **conditional}
    try:
        with build_opener(_NoRedirect()).open(Request(SOURCE, headers=headers), timeout=10) as response:
            if response.status != 200:
                raise ValueError("Unexpected catalog response")
            raw = response.read(MAX_BYTES + 1)
            size = response.headers.get("Content-Length")
            if len(raw) > MAX_BYTES or size is not None and int(size) != len(raw):
                raise ValueError("Incomplete or oversized catalog response")
            return 200, raw, response.headers
    except HTTPError as exc:
        if exc.code == 304:
            exc.close()
            return 304, None, exc.headers
        exc.close()
        raise


def default_cache_dir():
    base = os.environ.get("XDG_CACHE_HOME")
    if base and Path(base).is_absolute():
        root = Path(base)
    else:
        root = Path.home() / ("Library/Caches" if sys.platform == "darwin" else ".cache")
    return root / "else-human-bench" / "pricing"


def _canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


@contextmanager
def _writer(cache):
    # Serialize the check and its publication. A slow old fetch must not overwrite
    # a faster new one. A read-only cache still allows a fresh check for this run.
    with ExitStack() as resources:
        try:
            cache.mkdir(parents=True, mode=0o700, exist_ok=True)
            stream = resources.enter_context((cache / ".refresh.lock").open("ab"))
            resources.enter_context(exclusive_lock(stream))
        except OSError:
            resources.close()
            yield False
            return
        yield True


def _cached(cache):
    try:
        pointer = json.loads((cache / "current.json").read_bytes())
        digest = pointer["catalog_sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            return None, {}
        raw = (cache / (digest + ".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            return None, {}
        data = json.loads(raw)
        PriceCatalog(data)
        return data, pointer
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return None, {}


def _store(cache, data, metadata):
    raw = _canonical(data)
    digest = hashlib.sha256(raw).hexdigest()
    archive = cache / (digest + ".json")
    # Also repair a corrupt archive if its original contents have been fetched again.
    if not archive.is_file() or hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        _atomic(archive, raw)
    _atomic(cache / "current.json", _canonical(dict(metadata, catalog_sha256=digest)))


def _http_time(value):
    try:
        stamp = parsedate_to_datetime(value)
        return stamp.astimezone(timezone.utc) if stamp.tzinfo else None
    except (TypeError, ValueError, OverflowError):
        return None


def _fallback(cached, bundled, refresh, reason=None):
    data, mode = ((cached, "cached") if cached and cached["as_of"] >= bundled["as_of"]
                  else (bundled, "bundled"))
    status = {"mode": mode, "refresh": refresh, "as_of": data["as_of"]}
    if reason:
        status["reason"] = reason
    return data, status


def resolve_openrouter_catalog(pricing=None, offline=False, cache_dir=None, *, write_cache=True):
    """Return (complete JSON price catalog, JSON acquisition status). Dates are UTC."""
    if pricing is not None:
        data = pricing if isinstance(pricing, dict) else json.loads(Path(pricing).expanduser().read_bytes())
        PriceCatalog(data)
        return data, {"mode": "custom", "refresh": "pinned", "as_of": data["as_of"]}
    bundled = json.loads(CATALOG_PATH.read_bytes())
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    if offline:
        previous, _ = _cached(cache)
        return _fallback(previous, bundled, "offline")

    with (_writer(cache) if write_cache else nullcontext(False)) as writable:
        previous, pointer = _cached(cache)
        conditional = {}
        for key, header in (("etag","If-None-Match"), ("last_modified","If-Modified-Since")):
            value = pointer.get(key)
            if isinstance(value, str) and value and "\r" not in value and "\n" not in value:
                conditional[header] = value
        try:
            status_code, raw, headers = _fetch(conditional)
            now = _http_time(headers.get("Date")) or datetime.now(timezone.utc)
            day = now.date()
            if status_code == 304:
                if not conditional or previous is None:
                    raise ValueError("304 without a usable cached catalog")
                data = {**previous, "as_of": day.isoformat()}
                refresh = "not_modified"
            else:
                data = build_bytes(raw, day, require_complete=True)
                refresh = ("unchanged" if previous and previous.get("source_response_sha256") ==
                           data["source_response_sha256"] else "downloaded")
            source_version = _http_time(headers.get("Last-Modified"))
            last_version = _http_time(pointer.get("last_modified"))
            older_source = last_version and source_version and source_version < last_version
            if older_source or data["as_of"] < max(bundled["as_of"], (previous or {}).get("as_of", "")):
                return _fallback(previous, bundled, "older_response", "remote_catalog_predates_local_snapshot")
            PriceCatalog(data)
        except (OSError, HTTPException, ValueError, TypeError, KeyError, ArithmeticError, RecursionError) as exc:
            reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
            if isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError):
                reason = "invalid_or_incomplete_catalog"
            return _fallback(previous, bundled, "failed", reason)

        result = {"mode": "live", "refresh": refresh, "as_of": data["as_of"]}
        metadata = {}
        for key, header in (("etag","ETag"), ("last_modified","Last-Modified")):
            value = headers.get(header) or (pointer.get(key) if status_code == 304 else None)
            if value:
                metadata[key] = value
        if writable:
            try:
                _store(cache, data, metadata)
            except OSError:
                writable = False
        if not writable:
            result["cache_write"] = "unavailable" if write_cache else "disabled"
        return data, result


def resolve_catalog(pricing=None, offline=False, cache_dir=None, *, write_cache=True):
    """Use first-party, effective-dated standard API prices for ordinary runs."""
    from .native_refresh import native_catalog_for_run
    return native_catalog_for_run(pricing, offline, cache_dir, write_cache=write_cache)
