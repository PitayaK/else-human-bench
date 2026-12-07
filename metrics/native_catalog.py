"""Native, standard-online USD price periods and their auditable source evidence."""
import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from importlib.resources import files as package_files
from pathlib import Path

from .facts import instant

METHOD = "native-api-historical-usd-v1"
# The source tree and the portable zipapp have the same layout. The package's
# resource path works with both the filesystem and Python's ZIP loader.
CONFIG = package_files(__package__).parent.joinpath("config")
DIRECTORY = CONFIG.joinpath("native-prices")


def verified_until(as_of):
    """An observation date includes its entire UTC day."""
    return datetime.combine(date.fromisoformat(as_of) + timedelta(days=1), time.min, timezone.utc)


def tariff_time(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Historical tariff dates need an explicit time and UTC offset")
    return instant(value)


def load_native_catalog(directory=None):
    root = Path(directory) if directory is not None else DIRECTORY
    files = sorted((p for p in root.iterdir() if p.name.endswith(".json") and p.is_file()),
                   key=lambda p: p.name) if root.is_dir() else []
    if not files:
        raise ValueError("No verified native API price sources available")
    merged = {"method": METHOD, "currency": "USD", "unit": "USD_per_native_token",
              "selection": "模型厂商第一方、标准在线档、全球美元公开价，按请求发生时的有效费率估算。",
              "models": {}, "aliases": {}, "dated_aliases": {}, "sources": []}
    for path in files:
        part = json.loads(path.read_bytes())
        if any(part.get(key) != merged[key] for key in ("method", "currency", "unit")):
            raise ValueError(f"Invalid native API price source: {path.name}")
        checked = part["as_of"]
        limit = verified_until(checked)
        for model, info in part["models"].items():
            if model in merged["models"]:
                raise ValueError(f"Duplicate native model: {model}")
            periods = []
            for row in info["periods"]:
                end = row.get("valid_until")
                end = limit if end is None else min(limit, tariff_time(end))
                periods.append({**row, "valid_until": end.isoformat()})
            merged["models"][model] = {**info, "periods":periods}
        for alias, model in part.get("aliases", {}).items():
            if alias in merged["aliases"] and merged["aliases"][alias] != model:
                raise ValueError(f"Conflicting native model alias: {alias}")
            merged["aliases"][alias] = model
        for alias, entries in part.get("dated_aliases", {}).items():
            merged["dated_aliases"].setdefault(alias, []).extend(entries)
        merged["sources"].append({"file":path.name, "as_of":checked})
    merged["as_of"] = max(s["as_of"] for s in merged["sources"])
    return merged


@dataclass(frozen=True)
class Period:
    start: datetime
    end: datetime
    data: dict


def model_periods(data):
    models = {}
    limit = verified_until(data["as_of"])
    for model, info in data["models"].items():
        periods = []
        for row in info["periods"]:
            start = tariff_time(row["valid_from"])
            declared_end = row.get("valid_until")
            end = limit if declared_end is None else min(limit, tariff_time(declared_end))
            if (end <= start or not isinstance(row.get("pricing"), dict)
                    or not isinstance(row.get("source_url"), str) or not row["source_url"].startswith("https://")):
                raise ValueError(f"Invalid historical price period for {model}")
            extra = row.get("additional_sources", [])
            if not isinstance(extra,list) or any(not isinstance(url,str) or not url.startswith("https://") for url in extra):
                raise ValueError(f"Invalid additional tariff source for {model}")
            periods.append(Period(start, end, row))
        periods.sort(key=lambda p: p.start)
        if any(a.end > b.start for a,b in zip(periods,periods[1:])):
            raise ValueError(f"Overlapping historical price periods for {model}")
        models[model] = periods
    return models


def request_bounds(event):
    exact = instant(event.get("request_timestamp"))
    if exact:
        return exact, exact
    lower = instant(event.get("request_not_before"))
    upper = instant(event.get("timestamp"))
    if lower and upper and lower <= upper:
        return lower, upper
    return None


def covering_periods(periods, bounds):
    """Partition an inclusive possible-request interval by proven [start,end) tariffs."""
    lower, upper = bounds
    cursor = lower
    used = []
    for p in periods:
        if p.end <= cursor:
            continue
        if p.start > cursor:
            break
        used.append(p)
        if p.end > upper:
            return used
        cursor = p.end
    return []


def resolve_dated_alias(rows, client, event):
    bounds = request_bounds(event)
    if not bounds:
        return None
    included = [Period(instant(row["valid_from"]), instant(row["valid_until"]), row) for row in rows
                if ("clients" not in row or client in row["clients"]) and (not row.get("requires_thinking") or
                event.get("thinking_effort") in {"on","low","medium","high","max","xhigh"})]
    # A conflicting mapping even on part of the interval makes identity unprovable.
    identities = {p.data["model_id"] for p in included if p.end > bounds[0] and p.start <= bounds[1]}
    if len(identities) == 1 and covering_periods(sorted(included,key=lambda p:p.start), bounds):
        return identities.pop()
    return None
