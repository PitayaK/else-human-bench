"""Native usage and per-model list-price reconciliation, using invented models and prices."""
import copy
import unittest

from metrics.model_prices import PriceCatalog
from metrics.usage import tokens


def catalog():
    return {
        "as_of": "2026-06-01",
        "currency": "USD",
        "unit": "USD_per_native_token",
        "models": {
            "provider/a": {
                "canonical_slug": "provider/a-20260101",
                "pricing": {"prompt": "0.000001", "completion": "0.000008",
                            "input_cache_read": "0.0000002", "input_cache_write": "0.000002",
                            "input_cache_write_1h": "0.000004"},
            },
            "provider/b": {"pricing": {"prompt": "0.000003", "completion": "0.000012"}},
            "provider/free": {"pricing": {"prompt": "0", "completion": "0"}},
        },
        "aliases": {"documented-a": "provider/a"},
    }


def record(inp=0, read=0, write=0, out=0, **fields):
    return dict(is_observed=True, is_exact_split=True, total_tokens=inp + read + write + out,
                input_tokens=inp, cache_read_tokens=read, cache_write_tokens=write, output_tokens=out, **fields)


def aggregate(total, **fields):
    return dict(is_observed=True, is_exact_split=False, total_tokens=total, **fields)


def turn(usage, *events, display_model="display-only"):
    return dict(model_name=display_model, usage=usage, usage_events=list(events))


def session(client, *turns, **fields):
    return dict(client=client, turns=list(turns), **fields)


class PricingTests(unittest.TestCase):
    def test_actual_models_across_harnesses_and_a_mixed_model_turn(self):
        count = 1_000_000
        a = record(count, model_name="documented-a")
        b = record(count, model_name="provider/b")
        rows = [
            session("left", turn(record(2*count), a, b, display_model="provider/b")),
            session("right", turn(record(count, model_name="provider/a-20260101"))),
        ]
        result = tokens(rows, catalog())
        by_model = {r["model_id"]: r for r in result["by_model"]}
        self.assertEqual(result["total"]["total_tokens"], 3*count)
        self.assertEqual(result["total"]["priced_tokens"], 3*count)
        self.assertEqual(result["total"]["priced_subtotal_usd"], 5.0)
        self.assertEqual(by_model["provider/a"]["priced_subtotal_usd"], 2.0)
        self.assertEqual(by_model["provider/b"]["priced_subtotal_usd"], 3.0)
        self.assertEqual(result["by_client"]["left"]["priced_subtotal_usd"], 4.0)
        self.assertEqual(by_model["provider/a"]["by_client"]["left"]["native_tokens"], count)
        self.assertEqual(by_model["provider/a"]["by_client"]["right"]["native_tokens"], count)
        self.assertEqual(by_model["provider/a"]["logged_names"], ["documented-a", "provider/a-20260101"])

    def test_no_opus_or_final_turn_model_fallback_and_no_token_conversion(self):
        rows = [
            session("turn-label-only", turn(record(5), display_model="provider/a")),
            session("private-alias", turn(record(out=7, model_name="routing-label"))),
            session("native-total-only", turn(aggregate(11, model_name="provider/a"))),
        ]
        result = tokens(rows, catalog())
        total = result["total"]
        self.assertEqual(total["total_tokens"], 23)
        self.assertEqual(total["aggregate_only_tokens"], 11)
        self.assertEqual(total["exact_split_tokens"]["input_tokens"], 5)
        self.assertEqual(total["exact_split_tokens"]["output_tokens"], 7)
        self.assertEqual(total["priced_tokens"], 0)
        self.assertEqual(total["unpriced_tokens"], 23)
        self.assertIsNone(total["priced_subtotal_usd"])
        self.assertEqual(total["unpriced_reasons"], {
            "missing_model_attribution": 5, "model_not_in_catalog": 7, "missing_usage_split": 11,
        })

    def test_explicit_zero_free_price_and_missing_price_are_distinct(self):
        rows = [
            session("no-log", turn(None)),
            session("logged-zero", turn(record())),
            session("free", turn(record(17, model_name="provider/free"))),
            session("missing-rate", turn(record(read=19, model_name="provider/b"))),
        ]
        result = tokens(rows, catalog())
        clients = result["by_client"]
        self.assertIsNone(clients["no-log"]["total_tokens"])
        self.assertIsNone(clients["no-log"]["priced_subtotal_usd"])
        self.assertEqual(clients["logged-zero"]["total_tokens"], 0)
        self.assertEqual(clients["logged-zero"]["priced_subtotal_usd"], 0)
        self.assertEqual(clients["free"]["priced_tokens"], 17)
        self.assertEqual(clients["free"]["priced_subtotal_usd"], 0)
        self.assertIsNone(clients["missing-rate"]["priced_subtotal_usd"])
        self.assertEqual(clients["missing-rate"]["unpriced_tokens"], 19)

    def test_partial_rate_and_native_ttl_split_only_charge_observed_components(self):
        unit = 1_000_000
        rows = [
            session("native-ttl", turn(record(write=4*unit, model_name="provider/a",
                                              cache_write_5m_tokens=unit, cache_write_1h_tokens=3*unit))),
            session("unknown-ttl", turn(record(inp=unit, write=unit, model_name="provider/a"))),
            session("bad-ttl", turn(record(write=unit, model_name="provider/a",
                                           cache_write_5m_tokens=unit, cache_write_1h_tokens=unit))),
            session("missing-cache-price", turn(record(inp=unit, read=unit, model_name="provider/b"))),
        ]
        result = tokens(rows, catalog())
        self.assertEqual(result["total"]["total_tokens"], 9*unit)
        self.assertEqual(result["total"]["priced_tokens"], 6*unit)
        self.assertEqual(result["total"]["unpriced_tokens"], 3*unit)
        self.assertEqual(result["total"]["priced_subtotal_usd"], 18)
        self.assertEqual(result["total"]["unpriced_reasons"], {
            "cache_write_ttl_unknown": 2*unit, "missing_unit_price:cache_read_tokens": unit,
        })

    def test_time_and_size_tiers_are_applied_per_request_only(self):
        data = catalog()
        data["models"]["provider/a"]["pricing"]["overrides"] = [
            {"min_prompt_tokens": 1_000_000, "prompt": "0.000002"},
            {"utc_days": ["monday"], "utc_start": 800, "utc_end": 900, "completion": "0.000003"},
        ]
        base = dict(model_name="provider/a", is_single_request=True,
                    request_timestamp="2026-11-23T16:00:00+08:00")
        small = record(999_999, out=1_000_000, **base)
        large = record(1_000_001, out=1_000_000, **base)
        result = tokens([session("accurate", turn(record(2_000_000,out=2_000_000),small,large)),
                         session("size-unknown", turn(record(1_500_000, model_name="provider/a"))),
                         session("time-unknown", turn(record(out=1_000_000, model_name="provider/a",is_single_request=True)))],data)
        self.assertEqual(result["by_client"]["accurate"]["priced_subtotal_usd"], 9.0)
        self.assertEqual(result["by_client"]["size-unknown"]["unpriced_reasons"], {"tier_not_determined:input_tokens": 1_500_000})
        self.assertEqual(result["by_client"]["time-unknown"]["unpriced_reasons"], {"tier_not_determined:output_tokens": 1_000_000})

    def test_dated_alias_requires_client_time_and_thinking_evidence(self):
        data = catalog()
        data["dated_aliases"] = {"rotating": [
            {"clients": ["allowed"], "valid_from":"2026-06-01T00:00:00Z", "valid_until":"2026-06-10T00:00:00Z",
             "requires_thinking": True, "model_id":"provider/a"},
        ]}
        def use(date, thinking):
            return turn(record(1_000_000, model_name="rotating", request_timestamp=date, thinking_effort=thinking))
        start = "2026-06-01T00:00:00Z"
        rows = [session("allowed", use(start,"high"), use(start,"off"), use(None,"high"),
                        use("2026-06-10T00:00:00Z","on")), session("different", use(start,"max"))]
        result = tokens(rows, data)
        self.assertEqual(result["total"]["priced_tokens"], 1_000_000)
        self.assertEqual(result["total"]["unpriced_tokens"], 4_000_000)
        self.assertEqual(result["total"]["priced_subtotal_usd"], 1.0)

    def test_event_ledger_mismatch_residual_and_session_rollups(self):
        rows = [
            session("overrun", turn(record(9), record(10,model_name="provider/a"))),
            session("category-overrun", turn(record(9), record(out=9,model_name="provider/a"))),
            session("residual", turn(record(9), record(4,model_name="provider/a"))),
            session("session-only", turn(None), usage=record(3,model_name="provider/a")),
            session("rollup", turn(record(100_000)), usage=record(2,model_name="provider/a"),
                    unallocated_usage=record(500_000)),
            session("unallocated", turn(None), unallocated_usage=record(8),
                    unallocated_usage_events=[record(8,model_name="provider/b")]),
        ]
        result = tokens(rows, catalog())
        self.assertEqual(result["total"]["total_tokens"], 40)
        self.assertEqual(result["total"]["priced_tokens"], 17)
        self.assertEqual(result["total"]["unpriced_tokens"], 23)
        self.assertIsNone(result["by_client"]["overrun"]["priced_subtotal_usd"])
        self.assertEqual(result["by_client"]["residual"]["unpriced_tokens"],5)
        self.assertEqual(result["coverage"]["sessions_with_session_only_usage"], 2)

    def test_rounding_applied_after_summing_events_and_models(self):
        data=catalog()
        data["models"]["provider/a"]["pricing"]["prompt"]="0.003"
        data["models"]["provider/b"]["pricing"]["prompt"]="0.003"
        result=tokens([session("x",turn(record(1,model_name="provider/a"))),
                       session("y",turn(record(1,model_name="provider/b")))],data)
        self.assertEqual([row["priced_subtotal_usd"] for row in result["by_model"]], [0,0])
        self.assertEqual(result["total"]["priced_subtotal_usd"], .01)

    def test_standard_checkpoint_never_resolves_to_discounted_batch(self):
        data = catalog()
        data["models"]["provider/a:batch"] = dict(canonical_slug="provider/a-20260101", pricing={"prompt":"0.0000005"})
        resolver = PriceCatalog(data)
        self.assertEqual(resolver.resolve("provider/a-20260101", {}, "example"), "provider/a")
        self.assertEqual(resolver.resolve("provider/a:batch", {}, "example"), "provider/a:batch")

    def test_time_bound_and_reasoning_price(self):
        data = catalog()
        prices = data["models"]["provider/a"]["pricing"]
        prices["internal_reasoning"] = prices["completion"]
        prices["overrides"] = [{"utc_start":600, "utc_end":900, "prompt":"0.000003"}]
        def value(start, finish):
            event=record(1_000_000,out=1_000_000,model_name="provider/a",
                         request_not_before="2026-06-02T"+start+"Z",timestamp="2026-06-02T"+finish+"Z")
            return tokens([session("test",turn(event))],data)["total"]
        known=value("08:59:55", "08:59:57")
        self.assertEqual(known["priced_subtotal_usd"],11)
        boundary=value("08:59:55","09:00:01")
        self.assertEqual(boundary["unpriced_tokens"],1_000_000)
        self.assertEqual(boundary["priced_subtotal_usd"],8)

    def test_catalog_fingerprint_and_request_for_legacy_price_sheet(self):
        data=catalog()
        alternate=copy.deepcopy(data)
        alternate["models"]["provider/a"]["pricing"]["prompt"]="0.12"
        self.assertNotEqual(PriceCatalog(data).metadata["catalog_sha256"],PriceCatalog(alternate).metadata["catalog_sha256"])
        self.assertEqual(PriceCatalog(data).metadata["catalog_sha256"],PriceCatalog(dict(reversed(list(data.items())))).metadata["catalog_sha256"])
        with self.assertRaises(ValueError):
            tokens([], {"currency":"USD","per_million_tokens":{"input_tokens":15}})
        with self.assertRaises(ValueError):
            tokens([], dict(data,currency="EUR"))
        self.assertIsNone(tokens([],data)["total"]["priced_subtotal_usd"])


if __name__ == "__main__":
    unittest.main()
