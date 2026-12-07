"""Historical equivalent cost is restricted to the evidence-backed request window."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from metrics.native_catalog import METHOD, load_native_catalog
from metrics.model_prices import PriceCatalog
from metrics.usage import tokens
from tests.test_pricing import record, session, turn


def period(start, end, **rates):
    return {"valid_from":f"2026-06-{start:02}T00:00:00Z",
            "valid_until":f"2026-06-{end:02}T00:00:00Z" if end else None,
            "source_url":f"https://vendor.example/rates/{start}", "pricing":rates}


def catalog(*periods):
    return {"method":METHOD, "as_of":"2026-06-30", "unit":"USD_per_native_token", "currency":"USD",
            "models":{"vendor/model":{"periods":list(periods)}}, "aliases":{"model":"vendor/model"}}


def value(pricing, **params):
    event = record(model_name="model", **params)
    return tokens([session("app", turn(event))], pricing)


class HistoricalTariffs(unittest.TestCase):
    def test_boundary_per_category_and_detailed_period_evidence(self):
        pricing = catalog(period(1,10,prompt="0.000001",completion="0.000008"),
                          period(10,None,prompt="0.000002",completion="0.000008"))
        reported = value(pricing,inp=1_000_000,out=1_000_000, request_not_before="2026-06-09T23:59:58Z",
                         timestamp="2026-06-10T00:00:00Z")
        self.assertEqual(reported["total"]["priced_subtotal_usd"],8)
        self.assertEqual(reported["total"]["unpriced_reasons"],{"historical_price_ambiguous:input_tokens":1_000_000})
        self.assertEqual(len(reported["by_model"][0]["charges"][0]["price_periods"]),2)
        now = "2026-06-10T08:00:00+08:00"
        self.assertEqual(value(pricing,inp=1_000_000,request_timestamp=now)["total"]["priced_subtotal_usd"],2)

    def test_gap_prelaunch_after_verified_end_and_timezone(self):
        pricing = catalog(period(2,3,prompt="0.000001"),period(4,None,prompt="0.000001"))
        for params in [{"request_timestamp":"2026-06-01T23:00:00Z"},
                       {"request_not_before":"2026-06-02T08:00:00Z","timestamp":"2026-06-05T08:00:00Z"},
                       {"request_timestamp":"2026-07-01T00:00:00Z"}]:
            self.assertEqual(value(pricing,inp=10,**params)["total"]["unpriced_reasons"],
                             {"historical_price_not_covered":10})
        self.assertEqual(value(pricing,inp=10,timestamp="2026-06-06T08:00:00Z")["total"]["unpriced_reasons"],
                         {"pricing_time_unknown":10})

    def test_single_owned_response_uses_evidenced_turn_floor_without_changing_input(self):
        pricing = catalog(period(1,None,completion="0.000009"))
        receipt = record(out=1_000_000, model_name="model",timestamp="2026-06-20T10:00:02Z",is_single_request=True)
        obj = turn(receipt)
        obj["timestamp"]="2026-06-20T10:00:00Z"
        self.assertEqual(tokens([session("app",obj)],pricing)["total"]["priced_subtotal_usd"],9)
        self.assertNotIn("request_not_before",receipt)
        obj["timestamp"]="2026-06-20T11:00:00Z"
        self.assertEqual(tokens([session("app",obj)],pricing)["total"]["unpriced_reasons"],{"pricing_time_unknown":1_000_000})

    def test_unallocated_or_aggregate_events_do_not_inherit_adjacent_turn_time(self):
        pricing = catalog(period(1,None,completion="0.000009"))
        unknown = record(out=100,model_name="model",timestamp="2026-06-20T10:00:02Z")
        obj = turn(unknown)
        obj["timestamp"]="2026-06-20T10:00:00Z"
        s = session("app",obj,unallocated_usage={**unknown, "is_single_request":True})
        self.assertEqual(tokens([s],pricing)["total"]["unpriced_reasons"],{"pricing_time_unknown":200})

    def test_alias_validity_must_cover_request_and_match_thinking_evidence(self):
        p = catalog(period(1,None,prompt=".01"))
        p["dated_aliases"] = {"moving":[{"clients":["app"],"model_id":"vendor/model",
            "valid_from":"2026-06-01T00:00:00Z","valid_until":"2026-06-10T00:00:00Z","requires_thinking":True}]}
        e = record(inp=100,model_name="moving",thinking_effort="high",request_not_before="2026-06-09T10:00:00Z",
                   timestamp="2026-06-10T00:00:00Z")
        self.assertIsNone(tokens([session("app",turn(e))],p)["total"]["priced_subtotal_usd"])
        e["timestamp"]="2026-06-09T11:00:00Z"
        self.assertEqual(tokens([session("app",turn(e))],p)["total"]["priced_subtotal_usd"],1)
        e["thinking_effort"]="off"
        self.assertIsNone(tokens([session("app",turn(e))],p)["total"]["priced_subtotal_usd"])

    def test_cache_lifetime_and_threshold_prices_apply_only_to_verified_quantities(self):
        p = catalog(period(1,None,prompt="0.000001",input_cache_write_30m="0.000002",input_cache_write_12h="0.000004",
                           overrides=[{"min_prompt_tokens":250_000,"prompt":"0.000005"}]))
        common = dict(request_timestamp="2026-06-02T01:00:00Z",is_single_request=True)
        t = value(p,inp=250000,write=1_000_000,cache_write_30m_tokens=600000,cache_write_12h_tokens=400000,**common)
        self.assertEqual(t["total"]["priced_subtotal_usd"],4.05)
        self.assertEqual(value(p,write=10,**common)["total"]["unpriced_reasons"],{"cache_write_ttl_unknown":10})
        self.assertEqual(value(p,inp=300000,**{**common,"is_single_request":False})["total"]["unpriced_reasons"],
                         {"tier_not_determined:input_tokens":300000})

    def test_per_source_verification_cutoff_survives_pinned_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            one = catalog(period(1,None,prompt=".25"))
            two = copy.deepcopy(one)
            one["as_of"]="2026-06-10"
            two["models"]["other/model"]=two["models"].pop("vendor/model")
            two["aliases"]={"other":"other/model"}
            (root/"one.json").write_text(json.dumps(one))
            (root/"two.json").write_text(json.dumps(two))
            pinned = load_native_catalog(root)
            self.assertEqual(pinned["as_of"],"2026-06-30")
            self.assertEqual(PriceCatalog(pinned).metadata["method"],METHOD)
            self.assertEqual(value(pinned,inp=4,request_timestamp="2026-06-10T23:00:00Z")["total"]["priced_subtotal_usd"],1)
            self.assertIsNone(value(pinned,inp=4,request_timestamp="2026-06-11T00:00:00Z")["total"]["priced_subtotal_usd"])

    def test_overlapping_price_history_rejected(self):
        with self.assertRaises(ValueError):
            PriceCatalog(catalog(period(1,10,prompt=".1"),period(9,12,prompt=".1")))

    def test_invalid_metadata_does_not_expire_into_open_ended_price(self):
        for bad_end in ("", False, "yesterday", "2026-06-15"):
            with self.subTest(end=bad_end), self.assertRaises(ValueError):
                PriceCatalog(catalog({**period(1,10,prompt=".1"),"valid_until":bad_end}))
        for bad_rate in (-2, True, "NaN", "Infinity"):
            with self.subTest(rate=bad_rate), self.assertRaises(ValueError):
                PriceCatalog(catalog(period(1,10,prompt=bad_rate)))

    def test_same_rate_for_all_verified_cache_ttls_is_priceable(self):
        data = catalog(period(1,None,input_cache_write_30m="0.000001", input_cache_write_12h="0.000001"))
        total = value(data,write=1_000_000,request_timestamp="2026-06-03T12:00:00Z")["total"]
        self.assertEqual(total["priced_subtotal_usd"],1)
