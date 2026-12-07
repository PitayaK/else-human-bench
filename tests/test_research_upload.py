"""Offline tests for the binding between a research preview, upload, and receipt."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
import urllib.error
import urllib.request
import urllib.response
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import submit_anonymous
from semantic.research_contract import CONSENT_VERSION, RESEARCH_MAX_BYTES, RESEARCH_SCHEMA_VERSION


RECEIVER = "https://receiver.example/v1/submissions"
FIXTURE = Path(__file__).parent / "fixtures" / "research" / "complete.json"
SYNTHETIC_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jHuoAAAAASUVORK5CYII="
)


class Response(io.BytesIO):
    def __init__(self, payload, status=201, content_type="application/json"):
        super().__init__(payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8"))
        self.status = status
        self.headers = Message()
        self.headers["Content-Type"] = content_type


class ResearchUploadTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.file = Path(directory.name) / "anonymous_submission.json"
        self.body = FIXTURE.read_bytes()
        self.file.write_bytes(self.body)
        submission_id = json.loads(self.body)["submission_meta"]["submission_id"]
        self.receipt = {"status": "accepted", "submission_id": submission_id,
                        "payload_sha256": hashlib.sha256(self.body).hexdigest()}

    def invoke(self, *flags, receiver=RECEIVER, exit_code=0):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            status = submit_anonymous.main(["--file", str(self.file), "--endpoint", receiver, *flags])
        self.assertEqual(status, exit_code)
        return output.getvalue()

    def test_non_sending_modes_even_when_confirm_is_present(self):
        with patch("urllib.request.build_opener") as opener:
            self.invoke()
            self.invoke("--dry-run", "--confirm-upload")
            self.assertEqual(list(self.file.parent.iterdir()), [self.file])
            preview = self.invoke("--preview", "--confirm-upload")
            self.assertIn(str(self.file), preview)
            self.assertIn(RECEIVER, preview)
            self.assertIn(self.receipt["payload_sha256"], preview)
            self.assertIn(CONSENT_VERSION, preview)
            opener.assert_not_called()

    def test_confirm_requires_unchanged_previewed_content_receiver_and_notice(self):
        with patch("urllib.request.build_opener") as opener:
            with self.assertRaisesRegex(ValueError, "Preview this exact file"):
                self.invoke("--confirm-upload")
            self.invoke("--preview")
            self.file.write_bytes(self.body + b"\n")
            with self.assertRaisesRegex(ValueError, "Preview this exact file"):
                self.invoke("--confirm-upload")
            self.file.write_bytes(self.body)
            with self.assertRaisesRegex(ValueError, "Preview this exact file"):
                self.invoke("--confirm-upload", receiver="https://other.example/v1/submissions")
            with patch.object(submit_anonymous, "CONSENT_VERSION", "different-notice"):
                with self.assertRaisesRegex(ValueError, "Preview this exact file"):
                    self.invoke("--confirm-upload")
            opener.assert_not_called()

    def test_exact_bytes_and_stable_private_credential_on_retry(self):
        requests = []

        def collect(request, timeout):
            requests.append(request)
            if len(requests) == 1:
                raise urllib.error.URLError("private transport diagnostic")
            return Response(self.receipt, status=200)

        with patch("urllib.request.build_opener", return_value=SimpleNamespace(open=collect)):
            preview = self.invoke("--preview")
            seal, = self.file.parent.glob(".anonymous_submission.json.research-*.json")
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(seal.stat().st_mode), 0o600)
            token = json.loads(seal.read_text())["receipt_bearer"]
            self.assertRegex(token, r"^[0-9a-f]{64}$")
            self.assertNotIn(token, preview)
            with self.assertRaisesRegex(RuntimeError, "No receipt from the receiver") as error:
                self.invoke("--confirm-upload")
            self.assertNotIn("private transport diagnostic", str(error.exception))
            self.invoke("--preview")
            received = self.invoke("--confirm-upload")
        self.assertNotIn(token, received)
        self.assertEqual(json.loads(received)["server_response"], self.receipt)
        self.assertEqual(len(requests), 2)
        for request in requests:
            self.assertEqual(request.get_method(), "POST")
            self.assertEqual(request.full_url, RECEIVER)
            self.assertEqual(request.data, self.body)
            self.assertEqual(request.get_header("Authorization"), f"Bearer {token}")
            self.assertEqual(request.get_header("X-bench-consent-version"), CONSENT_VERSION)
            self.assertEqual(request.get_header("X-bench-schema-version"), RESEARCH_SCHEMA_VERSION)

    def test_mismatched_receipt_is_not_accepted_or_printed(self):
        self.invoke("--preview")
        wrong = {**self.receipt, "payload_sha256": "untrusted response detail"}
        for receipt, status in ((wrong, 201), (self.receipt, 202), ({"accepted": True}, 200)):
            with self.subTest(receipt=receipt, status=status):
                opener = SimpleNamespace(open=lambda *a, **kw: Response(receipt, status=status))
                with patch("urllib.request.build_opener", return_value=opener):
                    with self.assertRaisesRegex(RuntimeError, "matching receipt") as error:
                        self.invoke("--confirm-upload")
                    self.assertNotIn("untrusted response detail", str(error.exception))

    def test_rejects_redirect_before_sending_to_second_receiver(self):
        requests = []

        class RedirectSource(urllib.request.BaseHandler):
            handler_order = 400

            def https_open(self, request):
                requests.append(request.full_url)
                self.headers = Message()
                self.headers["Location"] = "https://other.example/v1/submissions"
                response = urllib.response.addinfourl(io.BytesIO(b"private response"), self.headers, request.full_url, 302)
                response.msg = "Found"
                return response

        self.invoke("--preview")
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), RedirectSource(), submit_anonymous._RejectRedirects()
        )
        with patch("urllib.request.build_opener", return_value=opener):
            with self.assertRaisesRegex(RuntimeError, "HTTP 302") as error:
                self.invoke("--confirm-upload")
            self.assertNotIn("private response", str(error.exception))
        self.assertEqual(requests, [RECEIVER])

    def test_insecure_or_ambiguous_receivers_never_create_a_preview_seal(self):
        with patch("urllib.request.build_opener") as opener:
            for receiver in (
                "http://localhost.example/v1/submissions",
                "https://token@receiver.example/v1/submissions",
                "https://receiver.example/v1/submissions?token=private",
                "https://receiver.example/wrong-path",
            ):
                with self.subTest(receiver=receiver):
                    with self.assertRaisesRegex(ValueError, "Receiver must"):
                        self.invoke("--preview", receiver=receiver)
            opener.assert_not_called()
            self.assertEqual(list(self.file.parent.iterdir()), [self.file])

    def test_file_over_collector_limit_cannot_be_prepared(self):
        self.file.write_bytes(self.body.ljust(RESEARCH_MAX_BYTES + 1, b" "))
        with patch("urllib.request.build_opener") as opener:
            with self.assertRaisesRegex(ValueError, "size limit"):
                self.invoke("--preview")
            opener.assert_not_called()
            self.assertEqual(list(self.file.parent.iterdir()), [self.file])

    def record(self, decision, endpoint=RECEIVER):
        arguments = ["--eval-dir", str(self.file.parent), "--record-consent", decision]
        if endpoint is not None:
            arguments.extend(["--endpoint", endpoint])
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(submit_anonymous.main(arguments), 0)
        return output.getvalue()

    def test_default_receiver_uploads_and_fetches_after_recorded_share_choice(self):
        self.file.unlink()
        endpoint = "https://else-human-bench-official-test-pitayaks-projects.vercel.app/v1/submissions"
        responses = [Response(self.receipt), Response(SYNTHETIC_PNG, status=200, content_type="image/png")]
        with patch.dict(os.environ, clear=True), patch("urllib.request.build_opener") as opener:
            self.assertEqual(json.loads(self.record("share_and_poster", None))["endpoint"], endpoint)
            opener.assert_not_called()
            self.file.write_bytes(self.body)
            open_request = opener.return_value.open
            open_request.side_effect = responses
            with contextlib.redirect_stdout(io.StringIO()) as output:
                result = submit_anonymous.main(["--file", str(self.file), "--confirm-upload"])
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(output.getvalue())["poster"]["status"], "saved")
        post, poster = [call.args[0] for call in open_request.call_args_list]
        self.assertEqual((post.method, post.full_url), ("POST", endpoint))
        self.assertEqual((poster.method, poster.full_url),
                         ("GET", f"{endpoint}/{self.receipt['submission_id']}/poster"))
        self.assertEqual(post.get_header("Authorization"), poster.get_header("Authorization"))

    def test_prior_share_automatically_binds_and_reuses_one_file(self):
        self.file.unlink()
        printed = self.record("share_and_poster")
        path = self.file.parent / ".research-consent.json"
        record = json.loads(path.read_bytes())
        token = record["receipt_bearer"]
        self.assertEqual(record["endpoint"], RECEIVER)
        self.assertEqual(record["consent_version"], CONSENT_VERSION)
        self.assertRegex(record["recorded_at_utc"], r"T\d\d:\d\d:\d\dZ$")
        self.assertNotIn(token, printed)
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.file.write_bytes(self.body)

        sent = []

        def collect(request, timeout):
            sent.append(request)
            if request.method == "GET":
                return Response(SYNTHETIC_PNG, status=200, content_type="image/png")
            return Response(self.receipt, status=201 if len(sent) == 1 else 200)

        with (
            patch("urllib.request.build_opener", return_value=SimpleNamespace(open=collect)),
            patch.dict(os.environ, {"LC_ALL": "en_US.UTF-8"}, clear=True),
        ):
            with self.assertRaisesRegex(ValueError, "differs from the pre-evaluation"):
                self.invoke("--confirm-upload", receiver="https://unapproved.example/v1/submissions")
            first = self.invoke("--confirm-upload", "--interaction-language", "zh-Hant-TW")
            self.assertNotIn(token, first)
            self.assertEqual(json.loads(first)["status_code"], 201)
            self.assertEqual(json.loads(first)["poster"]["status"], "saved")
            poster = self.file.parent / "else-human-bench-poster.png"
            self.assertEqual(poster.read_bytes(), SYNTHETIC_PNG)
            second = json.loads(self.invoke("--confirm-upload"))
            self.assertEqual(second["status_code"], 200)
            self.assertEqual(second["poster"]["file"], str(poster))
            self.file.write_bytes(self.body + b"\n")
            with self.assertRaisesRegex(ValueError, "different file or receiver"):
                self.invoke("--confirm-upload")
        self.assertEqual([request.method for request in sent], ["POST", "GET", "POST", "GET"])
        self.assertEqual([request.data for request in sent], [self.body, None, self.body, None])
        self.assertEqual([request.get_header("Authorization") for request in sent], [f"Bearer {token}"] * 4)
        for request, language in zip(sent[1::2], ("zh-CN", "en-US")):
            self.assertEqual(request.full_url, f"{RECEIVER}/{self.receipt['submission_id']}/poster")
            self.assertEqual(request.get_header("Accept-language"), language)

    def test_poster_locale_precedence(self):
        for host, env, system, expected in (
            ("en-GB", {"LC_ALL": "zh_CN.UTF-8"}, "zh_TW", "en-US"),
            (None, {"LC_ALL": "zh_CN.UTF-8", "LC_MESSAGES": "en_US"}, "en_US", "zh-CN"),
            (None, {"LC_MESSAGES": "ja_JP", "LANG": "zh-CN"}, "zh_TW", "en-US"),
            (None, {"LC_MESSAGES": "", "LANG": "ZH_HK.Big5"}, None, "zh-CN"),
            (None, {}, "zh_TW", "zh-CN"),
            (None, {}, None, "en-US"),
        ):
            with self.subTest(host=host, env=env, system=system):
                with patch.dict(os.environ, env, clear=True), patch.object(submit_anonymous, "_system_locale", return_value=system):
                    self.assertEqual(submit_anonymous._poster_language(host), expected)
        command_result = SimpleNamespace(returncode=0, stdout='(\n    "zh-Hans-CN",\n    "en-US"\n)\n')
        with (
            patch.object(submit_anonymous.sys, "platform", "darwin"),
            patch.object(submit_anonymous.subprocess, "run", return_value=command_result),
            patch.dict(os.environ, {}, clear=True),
        ):
            self.assertEqual(submit_anonymous._poster_language(None), "zh-CN")

    def test_poster_http_failures_preserve_upload_and_allow_get_only_retry(self):
        self.file.unlink()
        self.record("share_and_poster")
        self.file.write_bytes(self.body)
        poster = self.file.parent / "else-human-bench-poster.png"
        requests = []

        def respond(request, timeout):
            requests.append(request)
            if request.method == "POST":
                return Response(self.receipt)
            code, body = replies.pop(0)
            if code == 200:
                return Response(SYNTHETIC_PNG, status=200, content_type="image/png")
            raise urllib.error.HTTPError(RECEIVER, code, "private diagnostic", None, io.BytesIO(body))

        replies = [
            (429, b"private diagnostic"),
            (503, b'{"error":"poster_not_available"}'),
            (409, b'{"error":"other_conflict"}'),
            (409, b'{"error":"poster_unscored"}'),
            (200, b""),
        ]
        with patch("urllib.request.build_opener", return_value=SimpleNamespace(open=respond)):
            output = self.invoke("--confirm-upload")
            uploaded = json.loads(output)
            self.assertTrue(uploaded["uploaded"])
            self.assertEqual(uploaded["poster"]["status_code"], 429)
            self.assertIn("--fetch-poster", uploaded["poster"]["message"])
            self.assertNotIn("private diagnostic", output)
            retry = json.loads(self.invoke("--fetch-poster", exit_code=1))
            self.assertEqual(retry["status_code"], 503)
            self.assertIn("--fetch-poster", retry["message"])
            unknown = json.loads(self.invoke("--fetch-poster", exit_code=1))
            self.assertEqual(unknown["status"], "unavailable")
            unscored = json.loads(self.invoke("--fetch-poster"))
            self.assertEqual(unscored["status"], "unscored")
            self.assertFalse(poster.exists())
            self.file.unlink()  # The saved receipt supplies the ID and endpoint.
            self.assertEqual(json.loads(self.invoke("--fetch-poster"))["status"], "saved")
            self.assertEqual(poster.read_bytes(), SYNTHETIC_PNG)
        self.assertEqual([request.method for request in requests], ["POST"] + ["GET"] * 5)
        self.assertEqual(len({request.get_header("Authorization") for request in requests}), 1)

    def test_poster_validation_and_failed_replace_leave_previous_png_intact(self):
        self.invoke("--preview")
        poster = self.file.parent / "else-human-bench-poster.png"
        poster.write_bytes(b"previous local image")
        for content_type, image in (("text/plain", SYNTHETIC_PNG), ("image/png", b"not a PNG")):
            with self.subTest(content_type=content_type):
                response = Response(image, status=200, content_type=content_type)
                with patch("urllib.request.build_opener", return_value=SimpleNamespace(open=lambda *a, **kw: response)):
                    self.assertEqual(json.loads(self.invoke("--fetch-poster", exit_code=1))["status"], "unavailable")
                self.assertEqual(poster.read_bytes(), b"previous local image")
        valid = Response(SYNTHETIC_PNG, status=200, content_type="image/png")
        with (
            patch("urllib.request.build_opener", return_value=SimpleNamespace(open=lambda *a, **kw: valid)),
            patch.object(submit_anonymous.os, "replace", side_effect=OSError("private write details")),
        ):
            output = self.invoke("--fetch-poster", exit_code=1)
        self.assertNotIn("private write details", output)
        self.assertEqual(poster.read_bytes(), b"previous local image")
        self.assertEqual(list(self.file.parent.glob(".bench-poster-*")), [])

    def test_local_choice_blocks_upload_and_cannot_be_replaced(self):
        with self.assertRaisesRegex(ValueError, "before evaluation"):
            self.record("share_and_poster")
        self.file.unlink()
        self.record("local_only")
        self.file.write_bytes(self.body)
        self.assertIsNone(json.loads((self.file.parent / ".research-consent.json").read_bytes())["receipt_bearer"])
        with patch("urllib.request.build_opener") as opener:
            self.invoke("--preview")
            with self.assertRaisesRegex(ValueError, "local_only"):
                self.invoke("--confirm-upload")
            with self.assertRaisesRegex(ValueError, "local_only"):
                self.invoke("--fetch-poster")
            with self.assertRaisesRegex(ValueError, "already has a different research choice"):
                self.record("share_and_poster")
            opener.assert_not_called()

    def test_local_choice_stays_bound_to_the_evaluation_directory(self):
        self.file.unlink()
        self.record("local_only")
        with tempfile.TemporaryDirectory() as other:
            copied = Path(other) / self.file.name
            with patch.object(submit_anonymous, "build_and_save_submission") as build:
                with self.assertRaisesRegex(ValueError, "inside its evaluation directory"):
                    submit_anonymous.main(["--eval-dir", str(self.file.parent), "--output", str(copied), "--preview"])
                build.assert_not_called()
            if os.name == "posix":
                self.file.write_bytes(self.body)
                copied.symlink_to(self.file)
                with self.assertRaisesRegex(ValueError, "original evaluation directory"):
                    submit_anonymous.main(["--file", str(copied), "--preview"])

    def test_consent_without_receiver_is_local_and_cannot_authorize_future_endpoint(self):
        self.file.unlink()
        with patch.object(submit_anonymous, "_resolve_endpoint", return_value=(None, 20)):
            self.assertIsNone(json.loads(self.record("share_and_poster", None))["endpoint"])
            self.file.write_bytes(self.body)
            self.assertEqual(json.loads(self.invoke("--confirm-upload"))["reason"], "no_endpoint_configured")
        with patch("urllib.request.build_opener") as opener:
            with self.assertRaisesRegex(ValueError, "differs from the pre-evaluation"):
                self.invoke("--confirm-upload")
            opener.assert_not_called()

    def test_rate_limit_reports_retry_without_reading_response_body(self):
        self.invoke("--preview")
        blocked = urllib.error.HTTPError(RECEIVER, 429, "private", None, io.BytesIO(b"synthetic private response"))

        def rate_limit(request, timeout):
            raise blocked

        with patch("urllib.request.build_opener", return_value=SimpleNamespace(open=rate_limit)):
            with self.assertRaisesRegex(RuntimeError, r"HTTP 429.*Retry later") as failure:
                self.invoke("--confirm-upload")
        self.assertNotIn("private", str(failure.exception))

    def test_withdraw_uses_same_receipt_and_locks_out_later_repost(self):
        self.file.unlink()
        self.record("share_and_poster")
        self.file.write_bytes(self.body)
        requests = []
        expected = {"status": "withdrawn", "submission_id": self.receipt["submission_id"]}
        withdrawals = [Response({**expected, "submission_id": "wrong"}, status=200), Response(expected, status=200)]

        def respond(request, timeout):
            requests.append(request)
            if request.method == "POST":
                return Response(self.receipt)
            if request.method == "GET":
                return Response(SYNTHETIC_PNG, status=200, content_type="image/png")
            return withdrawals.pop(0)

        with patch("urllib.request.build_opener", return_value=SimpleNamespace(open=respond)):
            self.invoke("--confirm-upload")
            with self.assertRaisesRegex(RuntimeError, "matching withdrawal receipt"):
                self.invoke("--withdraw")
            self.file.write_bytes(self.body + b"\n")
            self.assertEqual(json.loads(self.invoke("--withdraw")), {**expected, "status_code": 200})
            self.assertTrue(json.loads(self.invoke("--withdraw"))["previously_confirmed"])
            self.file.write_bytes(self.body)
            with self.assertRaisesRegex(ValueError, "was withdrawn"):
                self.invoke("--confirm-upload")
            with self.assertRaisesRegex(ValueError, "was withdrawn"):
                self.invoke("--fetch-poster")
        post, _, first, second = requests
        for withdrawal in (first, second):
            self.assertEqual(withdrawal.get_method(), "DELETE")
            self.assertEqual(withdrawal.full_url, f"{RECEIVER}/{self.receipt['submission_id']}")
            self.assertEqual(withdrawal.get_header("Authorization"), post.get_header("Authorization"))
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE((self.file.parent / ".research-authorized-receipt.json").stat().st_mode), 0o600)
