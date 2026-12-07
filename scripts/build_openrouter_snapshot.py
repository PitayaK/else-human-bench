"""Project a saved public GET /api/v1/models response into an offline price catalog."""
import argparse
import hashlib
import json
from datetime import date

from decimal import Decimal, InvalidOperation
from pathlib import Path

SOURCE = "https://openrouter.ai/api/v1/models"
DOC = "https://openrouter.ai/docs/guides/overview/models"
CLAUDE = "https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions"
GPT = "https://developers.openai.com/api/reference/resources/responses/methods/create"
GPT_55 = "https://developers.openai.com/api/docs/models/gpt-5.5"
KIMI = "https://www.kimi.com/code/docs/kimi-code/models.html"
KIMI_RELEASES = "https://www.kimi.com/code/docs/en/kimi-code/whats-new.html"
DEEPSEEK = "https://api-docs.deepseek.com/updates/"
VERIFIED_THROUGH = "2026-11-26T00:00:00Z"  # Exclusive. Changing the price date does not extend model identity evidence.


def provider_aliases(models):
    """Provider-documented spellings only. Unchanged ids need no fuzzy rewriting."""
    aliases, sources = {}, {}
    for name in ("gpt-5.5", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
                 "gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra",
                 "gpt-6.2-astra", "gpt-6.2-sol"):
        if "openai/" + name in models:
            aliases[name], sources[name] = "openai/" + name, GPT
    if models.get("openai/gpt-5.5", {}).get("canonical_slug") == "openai/gpt-5.5-20260423":
        aliases["gpt-5.5-2026-04-23"] = "openai/gpt-5.5"
        sources["gpt-5.5-2026-04-23"] = GPT_55
    for label in ("claude-opus-4.6", "claude-opus-4.7", "claude-opus-4.8",
                  "claude-sonnet-4.6", "claude-opus-5", "claude-sonnet-5", "claude-opus-5.5",
                  "claude-sonnet-5.5", "claude-haiku-5.5", "claude-fable-5.1", "claude-fable-5.2"):
        model = "anthropic/" + label
        if model in models:
            for name in (label.replace(".", "-"), "anthropic." + label.replace(".", "-")):
                aliases[name], sources[name] = model, CLAUDE
    return aliases, sources


def dated_aliases(models):
    """Refuse alias identity outside documented provider/era/operating conditions."""
    result = {}
    def rule(names, model, client, start, end, thinking, source):
        if model in models:
            for name in names:
                result[name] = [dict(model_id=model, valid_from=start, valid_until=end,
                                     clients=[client], requires_thinking=thinking, source_url=source)]

    # Use a later full UTC day when the announcement gave a date but no switch time.
    # The lower end of the next release day is not the timestamp of an individual rollout.
    rule(("deepseek-flash",), "deepseek/deepseek-v4.1-flash-1017", "deepseek_dsh",
         "2026-10-18T00:00:00Z", VERIFIED_THROUGH, False, DEEPSEEK)
    rule(("k3", "kimi-code/k3"), "moonshotai/kimi-k3", "kimi_code",
         "2026-07-17T00:00:00Z", VERIFIED_THROUGH, True, KIMI)
    rule(("k3.1-pro", "kimi-code/k3.1-pro"), "moonshotai/kimi-k3.1-pro", "kimi_code",
         "2026-10-24T00:00:00Z", VERIFIED_THROUGH, False, KIMI)
    rule(("kimi-for-coding", "kimi-code/kimi-for-coding"), "moonshotai/kimi-k2.7-code", "kimi_code",
         "2026-06-13T00:00:00Z", "2026-09-10T00:00:00Z", True, KIMI_RELEASES)
    return result


def _validate_rules(prices):
    # Unknown override conditions are kept. Validate the fields our evaluator uses.
    for rule in prices.get("overrides", []):
        if not isinstance(rule, dict):
            raise ValueError("Invalid pricing override")
        if "min_prompt_tokens" in rule and (type(rule["min_prompt_tokens"]) is not int or rule["min_prompt_tokens"] < 0):
            raise ValueError("Invalid prompt pricing threshold")
        for key in ("utc_start", "utc_end"):
            if key in rule:
                hhmm = rule[key]
                if type(hhmm) is not int or not (0 <= hhmm < 2400 and hhmm % 100 < 60 or key == "utc_end" and hhmm == 2400):
                    raise ValueError("Invalid UTC pricing window")
        days = rule.get("utc_days", [])
        if not isinstance(days, list) or not all(isinstance(d, str) and d in {
                "monday","tuesday","wednesday","thursday","friday","saturday","sunday"} for d in days):
            raise ValueError("Invalid UTC pricing days")
    rate_keys = {"prompt", "completion", "input_cache_read", "input_cache_write", "input_cache_write_1h", "internal_reasoning"}
    if not {"prompt","completion"} <= prices.keys():
        raise ValueError("Missing model input or output price")
    for rates in [prices, *prices.get("overrides", [])]:
        for key in rate_keys.intersection(rates):
            try:
                n = Decimal(str(rates[key]))
            except InvalidOperation as exc:
                raise ValueError("Invalid token price") from exc
            if not n.is_finite() or n < 0 and not (rates is prices and key in {"prompt","completion"} and n == -1):
                raise ValueError("Invalid token price")


def build_bytes(raw, as_of, *, require_complete=False):
    def invalid_constant(token):
        raise ValueError(f"Invalid JSON numeric constant {token}")
    response = json.loads(raw, parse_constant=invalid_constant)
    if not isinstance(response, dict) or not isinstance(response.get("data"), list) or not response["data"]:
        raise ValueError("Empty or invalid public model list")
    rows = response["data"]
    if require_complete or "total_count" in response or "links" in response:
        links = response.get("links") or {}
        if (type(response.get("total_count")) is not int or response["total_count"] != len(rows)
                or not isinstance(links, dict) or "next" not in links or links["next"] is not None):
            raise ValueError("Incomplete public model list")
    models, excluded = {}, {}
    for model in rows:
        if (not isinstance(model, dict) or not isinstance(model.get("id"), str) or not model["id"].strip()
                or not isinstance(model.get("canonical_slug"), str) or not model["canonical_slug"].strip()
                or not isinstance(model.get("pricing"), dict)):
            raise ValueError("Invalid public model record")
        key, prices = model["id"], model["pricing"]
        if not isinstance(prices.get("overrides", []), list):
            raise ValueError("Invalid pricing override list")
        _validate_rules(prices)
        if key in models or key in excluded:
            raise ValueError(f"Duplicate model id {key}")
        if any(Decimal(prices[k]) < 0 for k in ("prompt","completion")):
            excluded[key] = "dynamic_price"
        elif key.startswith("~") or key.endswith("-latest") or key == "openrouter/free":
            excluded[key] = "rotating_model_or_router"
        else:
            models[key] = {"canonical_slug": model["canonical_slug"], "pricing": prices}
    if not models:
        raise ValueError("No priceable static model entries")
    aliases, sources = provider_aliases(models)
    return {
        "schema_version": 1, "as_of": as_of.isoformat(),
        "currency": "USD", "unit": "USD_per_native_token",
        "source_url": SOURCE, "documentation_url": DOC, "source_response_sha256": hashlib.sha256(raw).hexdigest(),
        "selection": "OpenRouter model-list pricing from the top provider for each listed model id at snapshot time.",
        "price_fields": "Prompt, completion and cache rates are USD per native token. Additional original pricing fields retain their source units (for example web_search per call). Missing rates are unknown; an explicit zero is free.",
        "overrides": "Original pricing.overrides arrays retain source order. Conditions use request prompt size and/or UTC schedule. Later applicable entries override earlier entries per field.",
        "input_model_rows": len(rows), "models": dict(sorted(models.items())),
        "excluded_models": dict(sorted(excluded.items())), "aliases": dict(sorted(aliases.items())),
        "alias_sources": dict(sorted(sources.items())), "dated_aliases": dated_aliases(models),
    }


def build(path, as_of):
    return build_bytes(path.read_bytes(), as_of)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("response", type=Path, help="Unmodified JSON from the public models endpoint")
    ap.add_argument("--as-of", type=date.fromisoformat, required=True, help="Date checked (YYYY-MM-DD)")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    snapshot = build(args.response, args.as_of)
    args.output.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
