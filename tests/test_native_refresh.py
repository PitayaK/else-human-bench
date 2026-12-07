from datetime import datetime, timezone
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from metrics.model_prices import PriceCatalog
from metrics.native_refresh import native_catalog_for_run
from parsers.codex import _Conversation


def bundle():
    return {"method":"native-api-historical-usd-v1","as_of":"2026-03-01","unit":"USD_per_native_token","currency":"USD",
            "models":{"openai/test":{"periods":[{"valid_from":"2026-02-01T00:00:00Z","valid_until":"2026-03-02T00:00:00Z",
                                                 "source_url":"https://openai.com/archive","pricing":{"prompt":"0.000001"}}]}}}


def quote(at, rate):
    return {"source_url":"https://developers.openai.com/api/docs/pricing.md","observed_at":at,
            "models":{"openai/test":{"prompt":rate}}}


def prices(catalog, at):
    model, rates, error = PriceCatalog(catalog).quote("openai/test",{"request_timestamp":at}, "codex")
    return format(rates.rate("prompt")[0], "f") if rates else None


class NativeRefresh(unittest.TestCase):
    def test_default_online_checks_and_offline_reuses_observations_without_backfilling_gaps(self):
        with TemporaryDirectory() as folder, patch("metrics.native_refresh.load_native_catalog", side_effect=bundle):
            times = [quote("2026-03-03T09:00:00Z","0.000002"),quote("2026-03-03T16:00:00Z","0.000002")]
            with patch("metrics.official_quotes.fetch_quote", side_effect=times) as fetch:
                native_catalog_for_run(cache_dir=folder)
                live,status = native_catalog_for_run(cache_dir=folder)
                stored,_ = native_catalog_for_run(cache_dir=folder,offline=True)
                pinned,_ = native_catalog_for_run(pricing=stored)
                self.assertEqual(fetch.call_count,2)
            self.assertEqual(status["sources"]["openai"]["status"],"confirmed")
            self.assertEqual(live,stored)
            self.assertEqual(live,pinned)
            self.assertEqual(prices(live,"2026-03-01T12:00:00Z"),"0.000001")
            self.assertIsNone(prices(live,"2026-03-02T12:00:00Z"))
            self.assertEqual(prices(live,"2026-03-03T12:00:00Z"),"0.000002")

    def test_conflicting_live_table_does_not_backdate_new_prices(self):
        with TemporaryDirectory() as folder, patch("metrics.native_refresh.load_native_catalog", side_effect=bundle):
            with patch("metrics.official_quotes.fetch_quote",return_value=quote("2026-03-01T14:30:00Z","0.000003")):
                data,status=native_catalog_for_run(cache_dir=folder)
            self.assertIsNone(prices(data,"2026-03-01T10:00:00Z"))
            self.assertEqual(prices(data,"2026-03-01T14:30:00Z"),"0.000003")
            self.assertEqual(prices(data,"2026-02-28T12:00:00Z"),"0.000001")
            with patch("metrics.official_quotes.fetch_quote",side_effect=OSError("offline")):
                backup,status=native_catalog_for_run(cache_dir=folder)
            self.assertEqual(backup,data)
            self.assertEqual(status["sources"]["openai"]["status"],"unavailable")

    def test_pricing_date_can_be_bounded_without_a_human_message_owner(self):
        conv = _Conversation("/workspace","gpt-a")
        start = datetime(2026,3,1,10,0,tzinfo=timezone.utc)
        conv.ingest({"type":"event_msg","timestamp":start.isoformat(),"payload":{
            "type":"task_started","turn_id":"native-a","started_at":int(start.timestamp())}})
        usage={"total_tokens":13,"input_tokens":10,"output_tokens":3}
        conv.ingest({"type":"token_usage_record","timestamp":"2026-03-01T10:01:00Z","payload":{
            "turn_id":"native-a","model":"gpt-a","thread_token_usage":usage,"usage":usage}})
        conv.build()
        item,=conv.unallocated_usage_events
        self.assertEqual(item["request_not_before"],start.isoformat(timespec="microseconds"))
        self.assertNotIn("request_timestamp",item)
