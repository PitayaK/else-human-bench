"""Synthetic-only credential fixtures. All material is generated locally and is unusable."""
from collections import Counter
import json
import unittest

from pipeline.redaction import redact_data, redact_text


class CredentialRules(unittest.TestCase):
    def test_all_prefixed_families_and_conservative_token_boundaries(self):
        mixed = "Fo2Ba9" * 7
        fixtures = {
            "openai_key": ["sk-" + mixed, "sk-proj-" + mixed, "sk-svcacct-" + mixed],
            "anthropic_key": ["sk-ant-api03-" + mixed],
            "openrouter_key": ["sk-or-v1-" + "c" * 64],
            "google_key": ["AIza" + "v" * 35],
            "vercel_token": ["vcp_" + mixed],
            "github_token": ["gh" + k + "_" + mixed for k in "pousr"] + ["github_pat_" + mixed],
            "gitlab_token": ["glpat-" + mixed],
            "aws_access_key_id": [k + "FAKE" * 4 for k in ("AKIA", "ASIA")],
            "stripe_key": [k + mixed for k in ("sk_live_", "rk_live_", "whsec_")],
            "slack_token": [p + mixed for p in ("xoxb-", "xoxp-", "xoxc-", "xoxe.xoxp-", "xapp-1-")]
                          + ["xoxd-" + mixed + "%2B%2F%3D"],
            "huggingface_token": ["hf_" + mixed],
            "notion_token": ["ntn_" + mixed, "secret_" + mixed],
            "supabase_token": ["sbp_" + "a" * 40, "sb_secret_" + mixed],
            "npm_token": ["npm_" + mixed],
            "pypi_token": ["pypi-" + mixed],
            "telegram_bot_token": ["123456789:" + mixed],
            "linear_key": ["lin_api_" + mixed],
            "groq_key": ["gsk_" + mixed],
            "jwt": ["eyJhbGciOiJub25lIn0.eyJ0ZXN0IjoxfQ." + mixed],
        }
        for category, keys in fixtures.items():
            for token in keys:
                with self.subTest(category=category):
                    counts = Counter()
                    self.assertEqual(redact_text("before " + token + " after", counts),
                                     f"before [REDACTED:{category}] after")
                    self.assertEqual(counts, {category: 1})
        url = "https://api.telegram.org/bot" + fixtures["telegram_bot_token"][0] + "/getMe?local=1"
        self.assertEqual(redact_text(url), "https://api.telegram.org/bot[REDACTED:telegram_bot_token]/getMe?local=1")

    def test_shell_flags_assignments_quoting_and_numeric_pins(self):
        fake = "Fake123ABC"
        counts = Counter()
        text = ("AWS_SECRET_ACCESS_KEY=" + "A" * 40 + "\n"
                + "export TEST_API_KEY='" + fake + "'\n"
                + 'r --token="' + fake + '" --password foo,bar#end --output results.txt\n'
                + r'r --token independent\ word --dry-run' + "\n"
                + "MY_PASSWORD=" + chr(96) + "/quoted/slash pw" + chr(96))
        result = redact_text(text, counts)
        self.assertEqual(result,
                         "AWS_SECRET_ACCESS_KEY=[REDACTED:aws_secret_key]\n"
                         "export TEST_API_KEY='[REDACTED:secret]'\n"
                         'r --token="[REDACTED:secret]" --password [REDACTED:secret] --output results.txt\n'
                         "r --token [REDACTED:secret] --dry-run\n"
                         + "MY_PASSWORD=" + chr(96) + "[REDACTED:secret]" + chr(96))
        self.assertEqual(counts, {"aws_secret_key": 1, "secret": 5})
        obj = {"PIN_PASSWORD": 5021, "ACCESS_TOKEN": False, "total_tokens": 73, "input_token": 12}
        expected = {**obj, "PIN_PASSWORD":"[REDACTED:secret]"}
        self.assertEqual(redact_data(obj), expected)
        self.assertEqual(json.loads(redact_text(json.dumps(obj))), expected)

    def test_headers_cookies_queries_urls_and_private_keys(self):
        counts = Counter()
        text = ('curl -H \'Authorization: Bearer fakeOPAQUE123\' -H \'x-api-key: fakeHeader123\' '
                '-H \'Cookie: session_id="fake-cookie"; ui=light; sb-syntheticproject-auth-token.0=part123\'')
        self.assertEqual(redact_text(text, counts),
                         'curl -H \'Authorization: Bearer [REDACTED:bearer_token]\' -H \'x-api-key: [REDACTED:secret]\' '
                         '-H \'Cookie: session_id="[REDACTED:cookie]"; ui=light; sb-syntheticproject-auth-token.0=[REDACTED:cookie]\'')
        self.assertEqual(counts, {"bearer_token":1,"secret":1,"cookie":2})
        for scheme in ("postgres", "postgresql+psycopg", "mysql", "mongodb+srv", "redis", "rediss"):
            text = scheme + "://reader:fake%40ab@part@db.example/data?token=Fake006&commit=" + "d" * 40
            self.assertEqual(redact_text(text), scheme + "://reader:[REDACTED:url_password]@db.example/data?"
                             "token=[REDACTED:secret]&commit=" + "d" * 40)
        for linebreak in ("\n", r"\n"):
            for label in ("PRIVATE KEY","OPENSSH PRIVATE KEY","ENCRYPTED PRIVATE KEY","EC PRIVATE KEY"):
                body = linebreak.join(["-----BEGIN "+label+"-----", "QUJD" * 8, "-----END "+label+"-----"])
                self.assertEqual(redact_text("before "+body+" after"), "before [REDACTED:private_key] after")
            incomplete = "-----BEGIN RSA PRIVATE KEY-----" + linebreak + "QUJD"*8 + linebreak + "keep the following prose"
            self.assertEqual(redact_text(incomplete), "[REDACTED:private_key]"+linebreak+"keep the following prose")
        cert = "-----BEGIN CERTIFICATE-----\n"+"QUJD"*8+"\n-----END CERTIFICATE-----"
        self.assertEqual(redact_text(cert),cert)

    def test_nested_objects_repeated_headers_and_serialized_records(self):
        headers = {"Cookie": ["sid=opaque-cookie; lang=en", "session_id=other-cookie"],
                   "X-api-key": ["synthetic-1","synthetic-2"],
                   "Authorization": ["Bearer fakeOpaque01", "Basic QUJDREVGRw=="]}
        expected = {"Cookie":["sid=[REDACTED:cookie]; lang=en", "session_id=[REDACTED:cookie]"],
                    "X-api-key":["[REDACTED:secret]"] * 2,
                    "Authorization":["Bearer [REDACTED:bearer_token]", "Basic [REDACTED:basic_token]"]}
        self.assertEqual(redact_data({"headers":headers}), {"headers":expected})
        self.assertEqual(json.loads(redact_text(json.dumps(headers))),expected)
        rows = [{"value":"opaqueRaw!", "name":"x-api-key"}, {"name":"theme","value":"blue"}]
        clean = [{"value":"[REDACTED:secret]", "name":"x-api-key"}, rows[1]]
        self.assertEqual(redact_data(rows), clean)
        raw, want = json.dumps(rows, indent=2), json.dumps(clean, indent=2)
        for _ in range(3):
            self.assertEqual(redact_text(raw), want)
            raw, want = json.dumps(raw), json.dumps(want)
        self.assertEqual(redact_data({"cookies":[{"name":"JSESSIONID","value":"syntheticXYZ"}]}),
                         {"cookies":[{"name":"JSESSIONID","value":"[REDACTED:cookie]"}]})
        self.assertEqual(redact_text('{"TEST_API_KEY":\n   "opaque", "keep": 1}'),
                         '{"TEST_API_KEY":\n   "[REDACTED:secret]", "keep": 1}')

    def test_ordinary_identifiers_paths_digests_and_placeholders_survive(self):
        normal = {
            "session_id":"f537c7d7-0e46-4b61-8881-a6f06d921879", "candidate_id":"a"*64,
            "commit":"a"*40, "turn_id":"C7", "argument":"src/keys/token_cache.py",
            "url":"https://work.example/view?revision=" + "b"*40 + "&session_id=ordinary&locale=zh",
            "code":"def parse(api_key: str, password: bytes):\n    api_token=settings.provider.token\n"
                   "    return os.environ.get('API_TOKEN')",
            "schema":{"properties":{"password":{"type":"string"}}},
            "args":["get", "--token", "${CLI_AUTH}", "--password", "$ENV_VAR"],
            "enabled":False,
        }
        self.assertEqual(redact_data(normal), normal)
        self.assertEqual(redact_text(json.dumps(normal["schema"])), json.dumps(normal["schema"]))
        for dummy in ("<YOUR_KEY>","xxx","***","$ENV_VAR","${ENV_VAR}","true","false","None",
                      "your-api-key","[REDACTED:secret]"):
            self.assertEqual(redact_text("MY_TOKEN="+dummy), "MY_TOKEN="+dummy)
        self.assertEqual(redact_text('api_key: str = "opaqueValue"; keep()'),
                         'api_key: str = "[REDACTED:secret]"; keep()')
        self.assertEqual(redact_text("API_KEY=os.getenv('KEY')"),"API_KEY=os.getenv('KEY')")

    def test_idempotency_counts_and_redacted_dictionary_key_collision(self):
        k1, k2 = ("vcp_"+prefix*24 for prefix in ("a","b"))
        obj = {k1:"first", k2:"second", "[REDACTED:vercel_token]":"reserved",
               "nested":{"accessToken":"opaque1234","argv":["cmd","--token","opaque1234"]}}
        counts = Counter()
        clean = redact_data(obj, counts)
        self.assertNotIn(k1, json.dumps(clean))
        self.assertNotIn(k2, json.dumps(clean))
        self.assertCountEqual([v for v in clean.values() if isinstance(v,str)], ["first","second","reserved"])
        self.assertEqual(counts,{"vercel_token":2,"secret":2})
        again = Counter()
        self.assertEqual(redact_data(clean,again), clean)
        self.assertEqual(again, {})
        self.assertEqual(obj["nested"]["accessToken"],"opaque1234")


if __name__ == "__main__":
    unittest.main()
