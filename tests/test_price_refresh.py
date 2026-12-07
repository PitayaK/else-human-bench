from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from metrics.model_prices import PriceCatalog
from metrics.price_refresh import resolve_openrouter_catalog as resolve_catalog


DAY = "Mon, 01 Feb 2027 10:00:00 GMT"
NEXT = "Tue, 02 Feb 2027 10:00:00 GMT"
EARLY = "Mon, 01 Feb 2027 09:45:00 GMT"
LATE = "Mon, 01 Feb 2027 09:50:00 GMT"


def response(price="0.000001"):
    model = {"id":"example/demo","canonical_slug":"example/demo-20270101",
             "pricing":{"prompt":price,"completion":"0.000005"}}
    return {"data":[model],"total_count":1,"links":{"next":None}}


def ok(body, day=DAY, last_modified=EARLY):
    return 200, json.dumps(body).encode(), {"Date":day,"Last-Modified":last_modified}


class PriceRefreshTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = Path(self.directory.name)/"pricing"

    def resolve(self, **kwargs):
        return resolve_catalog(cache_dir=self.cache, **kwargs)

    def test_each_online_run_checks_and_offline_custom_never_contact_provider(self):
        body = response()
        checked = patch("metrics.price_refresh._fetch", side_effect=[
            ok(body), ok(body), (304, None, {"Date":NEXT})])
        with checked as fetch:
            first, status = self.resolve()
            self.assertEqual((status["mode"], status["refresh"]), ("live","downloaded"))
            second, status = self.resolve()
            self.assertEqual(first, second)
            self.assertEqual(status["refresh"],"unchanged")
            third,status = self.resolve()
            self.assertEqual(status, {"mode":"live","refresh":"not_modified","as_of":"2027-02-02"})
            self.assertEqual(third["models"],first["models"])
            self.assertEqual(fetch.call_args.args[0], {"If-Modified-Since": EARLY})
            self.assertEqual(self.resolve(offline=True), (third,{"mode":"cached","refresh":"offline","as_of":"2027-02-02"}))
            self.assertEqual(self.resolve(pricing=first), (first,{"mode":"custom","refresh":"pinned","as_of":"2027-02-01"}))
            self.assertEqual(fetch.call_count,3)
        for snapshot in (first, third):
            digest = PriceCatalog(snapshot).metadata["catalog_sha256"]
            path = self.cache/(digest+".json")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),digest)
            self.assertEqual(self.resolve(pricing=path)[0], snapshot)

    def test_bad_and_partial_responses_keep_a_verified_cache(self):
        base = response()
        bad_count = {**base, "total_count":2}
        paged = {**base, "links":{"next":"/api/v1/models?offset=1"}}
        bad_price = response("NaN")
        bad_price["data"][0]["pricing"]["overrides"] = [{"utc_days": "Monday"}]
        bad_tier = response()
        bad_tier["data"][0]["pricing"]["overrides"] = [{"min_prompt_tokens":"100k","prompt":"0.1"}]
        with patch("metrics.price_refresh._fetch", return_value=ok(base)):
            snapshot,_ = self.resolve()
        pointer = (self.cache/"current.json").read_bytes()
        for body in (bad_count,paged,bad_price,bad_tier,{"data":[]},{"error":"not authorized"},
                     {"data":[base["data"][0],base["data"][0]], "total_count":2, "links":{"next":None}}):
            with self.subTest(body=body),patch("metrics.price_refresh._fetch",return_value=ok(body)):
                selected,status = self.resolve()
                self.assertEqual(selected,snapshot)
                self.assertEqual((status["mode"],status["refresh"]),("cached","failed"))
                self.assertEqual((self.cache/"current.json").read_bytes(),pointer)

    def test_changed_prices_preserve_prior_snapshot_and_older_edge_cannot_roll_back(self):
        with patch("metrics.price_refresh._fetch", side_effect=[
            ok(response()), ok(response("0.000003"),last_modified=LATE), ok(response(),last_modified=EARLY)]):
            first,_ = self.resolve()
            newest,_ = self.resolve()
            selected,status = self.resolve()
        self.assertEqual(selected,newest)
        self.assertEqual(status["refresh"],"older_response")
        self.assertEqual(first["models"]["example/demo"]["pricing"]["prompt"],"0.000001")
        self.assertEqual(newest["models"]["example/demo"]["pricing"]["prompt"],"0.000003")
        for data in (first,newest):
            digest=PriceCatalog(data).metadata["catalog_sha256"]
            self.assertEqual(self.resolve(pricing=self.cache/(digest+".json"))[0],data)

    def test_failure_does_not_redate_bundled_or_use_a_corrupt_cached_file(self):
        with patch("metrics.price_refresh._fetch", side_effect=OSError("network")):
            original,status=self.resolve()
            self.assertEqual((status["mode"],status["refresh"],status["as_of"]),
                             ("bundled","failed",original["as_of"]))
        with patch("metrics.price_refresh._fetch",return_value=ok(response())):
            first,_=self.resolve()
        digest=PriceCatalog(first).metadata["catalog_sha256"]
        (self.cache/(digest+".json")).write_bytes(b'{}')
        with patch("metrics.price_refresh._fetch",side_effect=OSError("network")):
            data,status=self.resolve()
            self.assertEqual((data,status["mode"]), (original,"bundled"))
        with patch("metrics.price_refresh._fetch",return_value=ok(response())) as fetch:
            data,status=self.resolve()
            self.assertEqual(fetch.call_args.args[0], {})
            self.assertEqual(data,first)
            self.assertEqual(status["mode"],"live")

    def test_read_only_cache_does_not_discard_a_good_live_response(self):
        self.cache.write_text("intentionally not a directory")
        with patch("metrics.price_refresh._fetch", return_value=ok(response())):
            data,status = self.resolve()
        self.assertIn("example/demo",data["models"])
        self.assertEqual((status["mode"],status["cache_write"]), ("live","unavailable"))

    def test_new_price_date_does_not_extend_provider_alias_validity(self):
        body=response()
        row=body["data"][0]
        row.update(id="moonshotai/kimi-k3",canonical_slug="moonshotai/kimi-k3-checkpoint")
        with patch("metrics.price_refresh._fetch",return_value=ok(body)):
            data,_=self.resolve()
        self.assertEqual(data["as_of"],"2027-02-01")
        rule,=data["dated_aliases"]["k3"]
        self.assertEqual(rule["valid_until"],"2026-11-26T00:00:00Z")
        model=PriceCatalog(data).resolve("k3",{"timestamp":"2027-01-31T05:00:00Z","thinking_effort":"high"},"kimi_code")
        self.assertIsNone(model)

    def test_concurrent_refreshes_publish_complete_snapshots_in_check_order(self):
        active = peak = completed = 0
        state = threading.Lock()
        def remote(_):
            nonlocal active, peak, completed
            with state:
                active += 1
                peak = max(active, peak)
                completed += 1
                version = completed
            time.sleep(0.005)
            with state:
                active -= 1
            return ok(response(str(version)))
        with patch("metrics.price_refresh._fetch",side_effect=remote),ThreadPoolExecutor(4) as pool:
            snapshots = list(pool.map(lambda _: self.resolve()[0], range(4)))
        self.assertEqual((completed,peak), (4,1))
        saved,_ = self.resolve(offline=True)
        self.assertEqual(saved["models"]["example/demo"]["pricing"]["prompt"],"4")
        for snapshot in snapshots:
            digest = PriceCatalog(snapshot).metadata["catalog_sha256"]
            self.assertEqual(self.resolve(pricing=self.cache/(digest+".json"))[0],snapshot)

    def test_cache_inside_source_can_check_live_without_creating_any_files(self):
        with patch("metrics.price_refresh._fetch", return_value=ok(response())):
            data,status=self.resolve(write_cache=False)
        self.assertIn("example/demo",data["models"])
        self.assertEqual((status["mode"],status["cache_write"]),("live","disabled"))
        self.assertFalse(self.cache.exists())

    def test_offline_first_run_does_not_create_cache(self):
        with patch("metrics.price_refresh._fetch", side_effect=AssertionError("offline must not fetch")):
            _,status=self.resolve(offline=True)
            self.assertEqual((status["mode"],status["refresh"]), ("bundled","offline"))
            self.assertFalse(self.cache.exists())


if __name__ == "__main__":
    unittest.main()
