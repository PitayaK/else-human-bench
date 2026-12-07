"""Offline, native-token valuation at a dated public model price list."""
from collections import Counter, defaultdict
from datetime import timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
import hashlib
import json
from pathlib import Path

from .facts import TOKEN_FIELDS, instant
from . import native_catalog
from .native_catalog import load_native_catalog


CATALOG_PATH = native_catalog.CONFIG.joinpath("openrouter-prices.json")
METHOD = "openrouter-model-list-usd-v1"
RATE_KEYS = dict(zip(TOKEN_FIELDS, ("prompt", "input_cache_read", "input_cache_write", "completion")))
RATE_FIELDS = {"prompt", "completion", "input_cache_read", "input_cache_write", "input_cache_write_1h",
               "input_cache_write_12h", "input_cache_write_30m",
               "request", "image", "web_search", "internal_reasoning", "audio", "audio_output",
               "input_audio_cache_read", "input_audio_cache", "image_output", "image_token", "image_per_image", "discount"}
CONDITIONS = {"min_prompt_tokens", "utc_start", "utc_end", "utc_days"}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
CACHE_LIFETIMES = {
    "cache_write_5m_tokens": "input_cache_write",
    "cache_write_1h_tokens": "input_cache_write_1h",
    "cache_write_30m_tokens": "input_cache_write_30m",
    "cache_write_12h_tokens": "input_cache_write_12h",
}


def cents(amount):
    return float(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))


def usable_rate(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        rate = Decimal(str(value))
    except InvalidOperation:
        return None
    return rate if rate.is_finite() and rate >= 0 else None


def _in_window(rule, when):
    if "utc_days" in rule and WEEKDAYS[when.weekday()] not in rule["utc_days"]:
        return False
    hhmm = when.hour * 100 + when.minute
    start, end = rule.get("utc_start", 0), rule.get("utc_end", 2400)
    return start <= hhmm < end if start < end else hhmm >= start or hhmm < end


def _time_applies(rule, event):
    exact = instant(event.get("request_timestamp"))
    if exact:
        return _in_window(rule, exact.astimezone(timezone.utc))
    lo = instant(event.get("request_not_before"))
    hi = instant(event.get("timestamp"))
    if lo is None or hi is None or hi < lo:
        return None
    lo = lo.astimezone(timezone.utc)
    # Schedules repeat weekly. Test every point inside this bounded interval at
    # which the predicate can change, including midnight for weekday constraints.
    hi = min(hi.astimezone(timezone.utc), lo + timedelta(days=7))
    outcomes = {_in_window(rule, lo), _in_window(rule, hi)}
    day = lo.replace(hour=0, minute=0, second=0, microsecond=0)
    while day <= hi and len(outcomes) == 1:
        for hhmm in (0, rule.get("utc_start", 0), rule.get("utc_end", 2400)):
            boundary = day + timedelta(hours=hhmm // 100, minutes=hhmm % 100)
            if lo <= boundary <= hi:
                outcomes.add(_in_window(rule, boundary))
        day += timedelta(days=1)
    return outcomes.pop() if len(outcomes) == 1 else None


def rule_applies(rule, event):
    unknown = bool(rule.keys() - RATE_FIELDS - CONDITIONS)
    if "min_prompt_tokens" in rule:
        if event.get("is_exact_split"):
            prompt = sum(event[k] for k in TOKEN_FIELDS[:3])
            if prompt <= rule["min_prompt_tokens"]:
                return False  # Even the entire group is below the threshold.
            if not event.get("is_single_request"):
                unknown = True
        else:
            unknown = True
    if any(k in rule for k in ("utc_days", "utc_start", "utc_end")):
        applicable = _time_applies(rule, event)
        if applicable is False:
            return False
        if applicable is None:
            unknown = True
    return None if unknown else True


def effective_rate(prices, key, event):
    options = {usable_rate(prices.get(key))}
    for rule in prices.get("overrides", []):
        if key not in rule:
            continue
        applies = rule_applies(rule, event)
        rate = usable_rate(rule[key])
        if applies is True:
            options = {rate}
        elif applies is None:
            options.add(rate)
    if len(options) != 1:
        return None, "tier_not_determined"
    return options.pop(), "missing_unit_price"


def validate_native_rates(prices):
    overrides = prices.get("overrides", [])
    if not isinstance(overrides, list):
        raise ValueError("Native price overrides must be an ordered list")
    for values in [prices, *overrides]:
        if not isinstance(values, dict):
            raise ValueError("Native price tiers must be objects")
        allowed_metadata = {"overrides"} if values is prices else CONDITIONS
        for key, rate in values.items():
            if key in RATE_FIELDS:
                if rate is not None and usable_rate(rate) is None:
                    raise ValueError(f"Invalid native USD rate: {key}")
            elif key not in allowed_metadata:
                raise ValueError(f"Unsupported native price field: {key}")
    for rule in overrides:
        if "min_prompt_tokens" in rule and (type(rule["min_prompt_tokens"]) is not int or rule["min_prompt_tokens"] < 0):
            raise ValueError("Invalid native prompt threshold")
        for key in ("utc_start", "utc_end"):
            if key in rule:
                hhmm = rule[key]
                if type(hhmm) is not int or not 0 <= hhmm <= 2400 or hhmm % 100 >= 60:
                    raise ValueError("Invalid native price schedule")
        if "utc_days" in rule and (not isinstance(rule["utc_days"], list) or not rule["utc_days"]
                                   or not set(rule["utc_days"]).issubset(WEEKDAYS)):
            raise ValueError("Invalid native price schedule weekdays")


class PriceCatalog:
    def __init__(self, source=None):
        if source is None:
            source = load_native_catalog()
        data = source if isinstance(source, dict) else json.loads(Path(source).read_bytes())
        if (not isinstance(data, dict) or data.get("currency") != "USD" or data.get("unit") != "USD_per_native_token"
                or not isinstance(data.get("models"), dict) or not data.get("as_of")):
            raise ValueError("Price catalog needs a dated USD_per_native_token table indexed by model")
        self.models = data["models"]
        if data.get("method") not in (None, METHOD, native_catalog.METHOD):
            raise ValueError("Unrecognized price catalog method")
        self.historical = data.get("method") == native_catalog.METHOD
        self.periods = native_catalog.model_periods(data) if self.historical else {}
        for schedule in self.periods.values():
            for period in schedule:
                validate_native_rates(period.data["pricing"])
        versions = defaultdict(list)
        for model, info in self.models.items():
            if info.get("canonical_slug") and ":" not in model:
                versions[info["canonical_slug"]].append(model)
        # Batch and service-tier variants can publish the same permanent slug.
        self.canonical = {slug: ids[0] for slug, ids in versions.items() if len(ids) == 1}
        self.aliases = data.get("aliases", {})
        if any(target not in self.models for target in self.aliases.values()):
            raise ValueError("Model alias target is missing from the price catalog")
        self.dated_aliases = data.get("dated_aliases", {})
        if self.historical:
            for entries in self.dated_aliases.values():
                for entry in entries:
                    if (entry["model_id"] not in self.models or ("clients" in entry and not entry["clients"])
                            or instant(entry["valid_from"]) >= instant(entry["valid_until"])):
                        raise ValueError("Invalid native model alias period")
        self.metadata = {
            "method": native_catalog.METHOD if self.historical else METHOD,
            "as_of": data["as_of"], "currency": "USD", "unit": data["unit"],
            "source_url": data.get("source_url"), "model_count": len(self.models),
            "documentation_url": data.get("documentation_url"), "selection": data.get("selection"),
            "catalog_sha256": hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                                       ensure_ascii=False).encode()).hexdigest(),
        }
        if self.historical:
            self.metadata["source_urls"] = sorted({url for periods in self.periods.values() for period in periods
                for url in (period.data["source_url"], *period.data.get("additional_sources", []))})
            self.metadata["sources"] = data.get("sources", [])
            self.metadata["period_count"] = sum(map(len, self.periods.values()))

    def resolve(self, name, event, client):
        if not name:
            return None
        if name in self.dated_aliases:
            if self.historical:
                return native_catalog.resolve_dated_alias(self.dated_aliases[name], client, event)
            when = instant(event.get("request_timestamp") or event.get("timestamp"))
            for entry in self.dated_aliases[name]:
                if (client in entry["clients"] and when is not None
                        and instant(entry["valid_from"]) <= when < instant(entry["valid_until"])
                        and (not entry.get("requires_thinking")
                             or event.get("thinking_effort") in {"on","low","medium","high","max","xhigh"})):
                    return entry["model_id"]
            return None
        if name in self.models:
            return name
        if name in self.canonical:
            return self.canonical[name]
        provider = event.get("provider") or event.get("model_provider")
        qualified = f"{provider}/{name}"
        if provider and qualified in self.models:
            return qualified
        alias = self.aliases.get(name)
        if alias:
            # A standard vendor that explicitly reports a different namespace
            # outranks a bare alias. Proxy/host names are not model vendors.
            if provider in {"openai", "anthropic", "google", "deepseek", "moonshotai"} and not alias.startswith(provider+"/"):
                return None
            return alias
        # Published vendor names can be unqualified on their own native wire.
        # Require their exact suffix in the official namespace. Never strip a
        # version, variant, or arbitrary prefix to obtain a nearby priced model.
        if not provider or provider == "openai":
            if name.startswith("gpt-") and "openai/" + name in self.models:
                return "openai/" + name
        return None

    def quote(self, name, event, client):
        model_id = self.resolve(name, event, client)
        if model_id is None:
            reason = "model_not_in_catalog" if name else "missing_model_attribution"
            if self.historical and name in self.dated_aliases:
                reason = ("model_alias_not_valid_for_usage_time" if native_catalog.request_bounds(event)
                          else "pricing_time_unknown")
            return None, None, reason
        if not self.historical:
            return model_id, Quote([(self.models[model_id]["pricing"], event)], ()), None
        bounds = native_catalog.request_bounds(event)
        if not bounds:
            return model_id, None, "pricing_time_unknown"
        periods = native_catalog.covering_periods(self.periods[model_id], bounds)
        if not periods:
            return model_id, None, "historical_price_not_covered"
        choices, references = [], []
        for period in periods:
            row = period.data
            lower = max(bounds[0], period.start)
            upper = min(bounds[1], period.end - timedelta(microseconds=1))
            restricted = dict(event, request_not_before=lower.isoformat(), timestamp=upper.isoformat())
            choices.append((row["pricing"], restricted))
            references.append((period.start.isoformat(), period.end.isoformat(), row["source_url"]))
        return model_id, Quote(choices, tuple(references)), None


class Quote:
    """A rate is usable only when every applicable evidence-backed tariff agrees."""
    def __init__(self, choices, references):
        self.choices = choices
        self.references = references

    def has(self, key):
        return any(self._has_rate(prices, key) for prices, _ in self.choices)

    @staticmethod
    def _has_rate(prices, key):
        return key in prices or any(key in row for row in prices.get("overrides", []))

    def rate(self, key):
        values = set()
        for prices, event in self.choices:
            if key == "unspecified_cache_write":
                declared = [k for k in CACHE_LIFETIMES.values() if self._has_rate(prices, k)]
                rates = {effective_rate(prices, k, event) for k in declared}
                # Legacy price lists use the base key for the short/default TTL.
                # A price for only one specific lifetime cannot establish the cost
                # of arbitrary untagged writes if the general rate is unavailable.
                if "input_cache_write" not in declared and (not self.references or len(declared) < 2):
                    rates.add((None, "missing_unit_price"))
                if len(rates) > 1:
                    return None, "cache_write_ttl_unknown"
                values.add(rates.pop() if rates else (None, "missing_unit_price"))
            else:
                values.add(effective_rate(prices, key, event))
        if len(values) == 1:
            return values.pop()
        return None, "historical_price_ambiguous"


class Subtotal:
    def __init__(self):
        self.charges = Counter()
        self.unpriced = Counter()
        self.observed = False

    def add(self, category, n, quote, key):
        if not n:
            return
        rate, reason = quote.rate(key)
        if rate is None:
            self.unpriced[reason if reason == "cache_write_ttl_unknown" else reason + ":" + category] += n
        else:
            self.charges[(category, rate, quote.references)] += n

    def measure(self, event, quote, unavailable=None):
        self.observed = True
        total = event["total_tokens"]
        if not total:
            return
        if quote is None:
            self.unpriced[unavailable] += total
            return
        if not event.get("is_exact_split") or any(event.get(k) is None for k in TOKEN_FIELDS):
            self.unpriced["missing_usage_split"] += total
            return
        if sum(event[k] for k in TOKEN_FIELDS) != total:
            self.unpriced["inconsistent_usage_split"] += total
            return
        for category, key in RATE_KEYS.items():
            n = event[category]
            if category == "cache_write_tokens" and n:
                known = {field:event[field] for field in CACHE_LIFETIMES if field in event}
                if known and all(type(v) is int and v >= 0 for v in known.values()) and sum(known.values()) == n:
                    for field, amount in known.items():
                        self.add(field, amount, quote, CACHE_LIFETIMES[field])
                    continue
                self.add(category, n, quote, "unspecified_cache_write")
                continue
            if category == "output_tokens" and quote.has("internal_reasoning"):
                output_rate, _ = quote.rate(key)
                reasoning_rate, _ = quote.rate("internal_reasoning")
                if output_rate != reasoning_rate:
                    reasoning = event.get("reasoning_tokens")
                    if not isinstance(reasoning, int) or reasoning < 0 or reasoning > n:
                        self.unpriced["separate_reasoning_price"] += n
                        continue
                    self.add("reasoning_tokens", reasoning, quote, "internal_reasoning")
                    n -= reasoning
            self.add(category, n, quote, key)

    def merge(self, other):
        self.observed |= other.observed
        self.charges.update(other.charges)
        self.unpriced.update(other.unpriced)

    def render(self, *, detailed=False):
        priced = sum(self.charges.values())
        unpriced = sum(self.unpriced.values())
        amount = sum((rate * n for (_, rate, _), n in self.charges.items()), Decimal(0))
        available = self.observed and (priced > 0 or unpriced == 0)
        result = {"priced_tokens": priced, "unpriced_tokens": unpriced,
                  "priced_subtotal_usd": cents(amount) if available else None,
                  "usd_before_rounding": str(amount) if available else None,
                  "unpriced_reasons": dict(sorted(self.unpriced.items()))}
        if detailed:
            result["charges"] = [
                {"category": key, "native_tokens": n, "usd_per_token": str(rate),
                 **({"price_periods": [{"valid_from": lo, "valid_until": hi, "source_url": url}
                                       for lo,hi,url in references]} if references else {})}
                for (key, rate, references), n in sorted(self.charges.items())
            ]
        return result


def components(record, events):
    """Reconcile observations to their owning record, never increasing native usage."""
    if not events:
        yield record
        return
    total = record["total_tokens"]
    covered = sum(event["total_tokens"] for event in events)
    if covered > total or (record.get("is_exact_split") and any(
            sum(event[k] for event in events if event.get("is_exact_split")) > record[k] for k in TOKEN_FIELDS)):
        yield {**record, "model_name": None}
        return
    yield from events
    if covered < total:
        yield {"total_tokens": total - covered, "model_name": None, "is_exact_split": False}
