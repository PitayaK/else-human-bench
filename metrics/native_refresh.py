"""Combine reviewed historical tariffs with dated, first-party observations."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from http.client import HTTPException
from pathlib import Path

from .model_prices import PriceCatalog
from .native_catalog import load_native_catalog
from .price_refresh import _atomic, _canonical, _writer, default_cache_dir


def _load_history(path):
    if not path.is_file():
        return {}, True
    try:
        envelope = json.loads(path.read_bytes())
        data = envelope["observations"]
        if not isinstance(data, dict) or hashlib.sha256(_canonical(data)).hexdigest() != envelope["sha256"]:
            raise ValueError("Invalid price observation checksum")
        for rows in data.values():
            for row in rows:
                begin, end = (_when(row[k]) for k in ("first", "last"))
                if begin > end or not isinstance(row["models"], dict) or not row["source_url"].startswith("https://"):
                    raise ValueError("Invalid price observation")
        return data, True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}, False


def _when(value):
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("Expected a timezone-aware observation")
    return t.astimezone(timezone.utc)


def _normalized(value):
    if isinstance(value, list):
        return [_normalized(v) for v in value]
    if isinstance(value, dict):
        return {k:_normalized(v) for k,v in value.items()}
    if isinstance(value, str):
        try:
            return Decimal(value)
        except ArithmeticError:
            return value
    return value


def _record(rows, quote):
    stamp = _when(quote["observed_at"])
    if not quote["models"]:
        raise ValueError("No verified standard model rates")
    stamp_s = stamp.isoformat()
    if rows:
        previous = rows[-1]
        last = _when(previous["last"])
        if stamp < last:
            return "older_observation"
        same = _normalized(previous["models"]) == _normalized(quote["models"]) and previous["source_url"] == quote["source_url"]
        if stamp == last and not same:
            raise ValueError("Conflicting quotes at the same time")
        if same and last.date() == stamp.date():
            previous["last"] = stamp_s
            return "confirmed"
    rows.append({"first":stamp_s, "last":stamp_s, "models":quote["models"], "source_url":quote["source_url"]})
    return "recorded"


def _validate_quote(catalog, vendor, quote):
    observed = _when(quote["observed_at"])
    rates = quote["models"]
    if not rates or any(k not in catalog["models"] or k.split("/",1)[0] != vendor for k in rates):
        raise ValueError("Expected recognized models from a single official source")
    base = {"valid_from":observed.isoformat(), "valid_until":(observed+timedelta(microseconds=1)).isoformat(),
            "source_url":quote["source_url"]}
    PriceCatalog({"method":catalog["method"], "unit":catalog["unit"], "currency":catalog["currency"],
                  "as_of":observed.date().isoformat(),
                  "models":{k:{"periods":[{**base, "pricing":v}]} for k,v in rates.items()}})


def _apply_history(catalog, history):
    """Extend only beyond reviewed history; never backdate a newly discovered rate."""
    data = deepcopy(catalog)
    for provider, entries in sorted(history.items()):
        for sku in sorted({k for row in entries for k in row["models"]}):
            info = data["models"].get(sku)
            if not info or not info["periods"]:
                continue
            final = max(info["periods"], key=lambda p: _when(p["valid_until"]))
            boundary = _when(final["valid_until"])
            day_start = (boundary-timedelta(microseconds=1)).replace(hour=0, minute=0, second=0, microsecond=0)
            conflict = any(day_start <= _when(row["first"]) < boundary and sku in row["models"]
                           and _normalized(row["models"][sku]) != _normalized(final["pricing"]) for row in entries)
            if conflict:
                # Today's changed table has no retroactive effective time. Retain
                # the older days and quarantine the interval before the new observation.
                boundary = max(day_start, _when(final["valid_from"]))
                if boundary == _when(final["valid_from"]):
                    info["periods"].remove(final)
                else:
                    final["valid_until"] = boundary.isoformat()
            # Publication of a historical period takes precedence over cached observations.
            prev = None
            additions = []
            for entry in entries:
                first, last = _when(entry["first"]), _when(entry["last"])
                rates = entry["models"].get(sku)
                if not rates:
                    prev = None
                    continue
                # Only use an interval bounded by matching observations on the same
                # or consecutive UTC days. Different rates leave an uncovered gap.
                start = first
                if prev and _normalized(prev[1]) == _normalized(rates) and prev[2] == entry["source_url"] and (first.date()-prev[0].date()).days <= 1:
                    start = prev[0]
                prev = last, rates, entry["source_url"]
                stop = last + timedelta(microseconds=1)
                if stop <= boundary:
                    continue
                start = max(start, boundary)
                if additions and _when(additions[-1]["valid_until"]) >= start and _normalized(additions[-1]["pricing"]) == _normalized(rates) and additions[-1]["source_url"] == entry["source_url"]:
                    additions[-1]["valid_until"] = stop.isoformat()
                else:
                    # Even at the first observation the quote is only evidence at that instant.
                    if additions:
                        start = max(start, _when(additions[-1]["valid_until"]))
                    if start < stop:
                        additions.append({"valid_from":start.isoformat(), "valid_until":stop.isoformat(),
                                          "source_url":entry["source_url"], "pricing":rates,
                                          "basis":"observed_official_quotes"})
            if additions:
                info["periods"].extend(additions)
                data["as_of"] = max(data["as_of"], _when(additions[-1]["valid_until"]).date().isoformat())
    return data


def native_catalog_for_run(pricing=None, offline=False, cache_dir=None, *, write_cache=True):
    if pricing is not None:
        data = pricing if isinstance(pricing,dict) else json.loads(Path(pricing).expanduser().read_bytes())
        PriceCatalog(data)
        return data, {"mode":"custom", "refresh":"pinned", "as_of":data["as_of"]}
    catalog = load_native_catalog()
    cache = (Path(cache_dir) if cache_dir is not None else default_cache_dir()) / "native-history-v1"
    status = {"mode":"native", "refresh":"offline" if offline else "official_sources", "sources":{}}
    lock = _writer(cache) if write_cache and not offline else nullcontext(False)
    with lock as writable:
        history, intact = _load_history(cache/"history.json")
        if not intact:
            status["prior_cache"] = "invalid"
        if not offline:
            from .official_quotes import fetch_quote
            vendors = sorted({k.split("/")[0] for k in catalog["models"]})
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs = {v:pool.submit(fetch_quote, v, catalog) for v in vendors}
                for vendor, future in jobs.items():
                    try:
                        quote = future.result()
                        _validate_quote(catalog, vendor, quote)
                        rows = history.setdefault(vendor, [])
                        outcome = _record(rows, quote)
                        status["sources"][vendor] = {"status":outcome, "observed_at":quote["observed_at"],
                                                     "source_url":quote["source_url"], "model_count":len(quote["models"])}
                    except (OSError, HTTPException, ValueError, TypeError, KeyError, ArithmeticError) as exc:
                        status["sources"][vendor] = {"status":"unavailable", "reason":type(exc).__name__}
        data = _apply_history(catalog, history)
        PriceCatalog(data)
        if writable and any(x.get("status") in ("recorded","confirmed") for x in status["sources"].values()):
            try:
                envelope = {"observations":history, "sha256":hashlib.sha256(_canonical(history)).hexdigest()}
                _atomic(cache/"history.json", _canonical(envelope))
            except OSError:
                status["cache_write"] = "unavailable"
        status["as_of"] = data["as_of"]
        return data, status
