import unittest
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import patch

from metrics import official_quotes as quotes
from metrics.model_prices import PriceCatalog
from metrics.native_catalog import load_native_catalog

WHEN = datetime(2026, 11, 26, 12, tzinfo=timezone.utc)
OPENAI_COLS = "| Model | Short context input | Short context output | Short context cached input | Short context 30m write | Short context 12h write | Long context input | Long context output | Long context cached input | Long context 30m write | Long context 12h write |"
ASTRA = "| gpt-6.2-astra | $8.00 | $40.00 | $0.40 | $10.00 | $20.00 | $16.00 | $60.00 | $0.80 | $20.00 | $40.00 |"
CONTEXT = "Short context: ≤272K input tokens. Long context: >272K input tokens."
CLAUDE_COLS = "| Model | Base input tokens | 5m cache writes | 1h cache writes | Cache hits and refreshes | Output tokens |"
CLAUDE = "| Claude Opus 4.8 | $5 / MTok | $6.25 / MTok | $10 / MTok | $0.50 / MTok | $25 / MTok |"
CN_SCHEDULE = "Peak hours are 01:00 - 04:00 and 06:00 - 10:00 UTC, Monday through Friday, excluding Chinese public holidays."


def markdown_table(columns, row):
    return "\n".join((columns, "| " + " --- |" * (columns.count("|")-1), row))


def html_table(rows):
    return "<table>" + "".join("<tr>" + "".join("<td>" + c + "</td>" for c in row) + "</tr>" for row in rows) + "</table>"


class OfficialPriceReads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_native_catalog()

    def test_standard_only_and_complete_openai(self):
        standard = markdown_table(OPENAI_COLS, ASTRA)
        cheap = markdown_table(OPENAI_COLS, ASTRA.replace("$8.00", "$4.00"))
        page = f"Prices per 1M tokens.\n### Standard pricing data\n{standard}\n### Batch pricing data\n{cheap}\n{CONTEXT}"
        with patch.object(quotes, "_download", return_value=page):
            observed = quotes.fetch_quote("openai", self.catalog)
        model = observed["models"]["openai/gpt-6.2-astra"]
        self.assertEqual(model["prompt"], "0.000008")
        self.assertEqual(model["overrides"][0]["input_cache_write_12h"], "0.00004")
        with patch.object(quotes, "_download", return_value=page.replace("$20.00", "-")):
            with self.assertRaises(ValueError):
                quotes.fetch_quote("openai", self.catalog)
        with self.assertRaises(ValueError):
            quotes._openai(page.replace("272K", "300K"),self.catalog,WHEN)

    def test_anthropic_standard_excludes_batch(self):
        table = markdown_table(CLAUDE_COLS, CLAUDE)
        page = ("All prices are in USD. Global routing (the default) uses standard pricing.\n"
                "Claude 4.6 and later models include the full 1M token context window at standard pricing.\n"
                f"## Model pricing\n{table}\n## Batch processing\n{table.replace('$5 / MTok', '$2.50 / MTok')}")
        prices = quotes._anthropic(page,self.catalog,WHEN)["anthropic/claude-opus-4-8"]
        self.assertEqual(prices["prompt"], "0.000005")
        self.assertEqual(prices["input_cache_write_1h"], "0.00001")

    def test_kimi_literal_rows_require_all_five_rates(self):
        cols = ",".join("{title:`" + label + "`}" for label in ["Model","Input","Output","Cached Input","5m writes","1h writes"])
        row = "_jsx(_components.a,{href:`/guide/kimi-k3`,children:`kimi-k3`}),`$3.00 / MTok`,`$15 / MTok`,`$0.30 / MTok`,`$3 / MTok`,`$6 / MTok`"
        page = "1 MTok = 1,000,000 tokens\ncolumns:[" + cols + "],rows:[[" + row + "]]})"
        self.assertEqual(quotes._moonshotai(page,self.catalog,WHEN)["moonshotai/kimi-k3"]["input_cache_read"], "0.0000003")
        self.assertFalse(quotes._moonshotai(page.replace(",`$6 / MTok`", ""),self.catalog,WHEN))
        self.assertFalse(quotes._moonshotai(page.replace("Output", "Batch output"),self.catalog,WHEN))

    def test_deepseek_model_and_holiday_schedule(self):
        rows = [["MODEL","deepseek-flash(1)","deepseek-v4-pro"],["MODEL VERSION","DeepSeek-V4.1-Flash-1017","DeepSeek-V4-Pro-0813"],
                ["PRICING(2)","1M INPUT TOKENS (CACHE HIT)","OFF-PEAK","$0.003","$0.022"],["PEAK","$0.006","$0.044"],
                ["1M INPUT TOKENS (CACHE MISS)","OFF-PEAK","$0.15","$0.66"],["PEAK","$0.30","$1.32"],
                ["1M OUTPUT TOKENS","OFF-PEAK","$0.60","$1.98"],["PEAK","$1.20","$3.96"]]
        page = CN_SCHEDULE + html_table(rows)
        prices = quotes._deepseek(page,self.catalog,WHEN)["deepseek/deepseek-v4.1-flash-1017"]
        self.assertEqual(prices["prompt"], "0.00000015")
        self.assertEqual(prices["overrides"][0]["utc_start"],100)
        self.assertEqual(prices["overrides"][1]["completion"],"0.0000012")
        with self.assertRaises(ValueError):
            quotes._deepseek(page.replace("excluding","including"),self.catalog,WHEN)
        with self.assertRaises(ValueError):
            quotes._deepseek(page,self.catalog,datetime(2027,1,1,tzinfo=timezone.utc))
        self.assertFalse(quotes._deepseek(page.replace("Flash-1017","Flash-1217"),self.catalog,WHEN))

    def test_sol_promotion_preserves_old_cache_rate_and_the_unverified_cutover(self):
        book = PriceCatalog(self.catalog)
        event = {"input_tokens":1, "output_tokens":1, "cache_read_tokens":1, "cache_write_tokens":0,
                 "is_single_request":True, "is_exact_split":True}
        for timestamp, cached in (("2026-08-20T11:00:00Z","0.0000005"),("2026-08-22T09:00:00Z","0.0000004")):
            _, rate, _ = book.quote("gpt-5.6-sol",dict(event,request_timestamp=timestamp),"codex")
            self.assertEqual(rate.rate("input_cache_read")[0],Decimal(cached))
        _, rate, reason = book.quote("gpt-5.6-sol",dict(event,request_timestamp="2026-08-21T16:00:00Z"),"codex")
        self.assertIsNone(rate)
        self.assertEqual(reason,"historical_price_not_covered")


if __name__ == "__main__":
    unittest.main()
