import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data.preparation import prepare_normalized_jsonl
from data.privacy import (
    CompositePrivacyDetector,
    PrivacyConfig,
    PrivacyDetector,
    PrivacyFinding,
    RegexContextualPrivacyDetector,
    defang_url,
    inspect_and_sanitize_urls,
    is_valid_luhn,
    is_valid_verhoeff,
    screen_jsonl_stream,
    screen_record,
    screen_text,
)
from scripts.scan_privacy import main as scan_privacy_main


def _verhoeff_generate(eleven_digits: str) -> str:
    from data.privacy.detectors import _VERHOEFF_D, _VERHOEFF_P

    c = 0
    for idx, ch in enumerate(reversed(eleven_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    for d in range(10):
        if _VERHOEFF_D[c][_VERHOEFF_P[0][d]] == 0:
            return eleven_digits + str(d)
    raise RuntimeError("unreachable")


class PrivacyPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_detects_and_redacts_pii_without_exposing_raw_values_in_audit(self):
        fake_aadhaar = _verhoeff_generate("23456789012")
        aadhaar_formatted = f"{fake_aadhaar[:4]} {fake_aadhaar[4:8]} {fake_aadhaar[8:]}"
        sample = (
            f"Contact me at jane.doe@example.invalid or +91 98765 43210. "
            f"Aadhaar: {aadhaar_formatted}, PAN ABCPK1234F, "
            f"IFSC SBIN0001234 bank account 123456789012."
        )
        result = screen_text(
            sample,
            config=PrivacyConfig(quarantine_high_severity_threshold=10, quarantine_finding_threshold=10),
        )
        redacted = result["text"]
        self.assertIn("[REDACTED_EMAIL]", redacted)
        self.assertIn("[REDACTED_PHONE]", redacted)
        self.assertIn("[REDACTED_GOV_ID]", redacted)
        self.assertIn("[REDACTED_FINANCIAL_ID]", redacted)
        for sensitive in ("jane.doe@example.invalid", "98765", aadhaar_formatted, "ABCPK1234F", "SBIN0001234", "123456789012"):
            self.assertNotIn(sensitive, redacted)
            self.assertNotIn(sensitive, json.dumps(result["audit"]))

    def test_contextual_validators_avoid_blindly_flagging_arbitrary_numbers(self):
        benign = (
            "The model release v2.14.1 has 3087342080 parameters and sample id 999999999999 "
            "or reference code 1234567890123456 without card or bank context."
        )
        result = screen_text(benign)
        self.assertEqual(result["action"], "kept")
        self.assertEqual(result["audit"]["findings_count"], 0)
        self.assertTrue(is_valid_verhoeff(_verhoeff_generate("23456789012")))
        self.assertFalse(is_valid_luhn("1234567890123456"))

    def test_secrets_private_urls_and_active_html_trigger_quarantine_and_defanging(self):
        malicious = (
            "Click https://bit.ly/free-kyc or https://login.example.invalid/verify "
            "with <script>alert(1)</script> and token=https://app.example.invalid/?access_token=abc123xyz "
            "and ghp_123456789012345678901234567890"
        )
        result = screen_text(malicious)
        self.assertEqual(result["action"], "quarantined")
        self.assertIn("hxxps://bit[.]ly/free-kyc", result["text"])
        self.assertIn("hxxps://login[.]example[.]invalid/verify", result["text"])
        self.assertIn("[STRIPPED_SCRIPT]", result["text"])
        self.assertIn("[REDACTED_PRIVATE_URL]", result["text"])
        self.assertIn("[REDACTED_SECRET]", result["text"])
        self.assertEqual(result["audit"]["shorteners_detected"], 1)
        self.assertEqual(defang_url("http://evil.invalid/a.html"), "hxxp://evil[.]invalid/a.html")

        url_res = inspect_and_sanitize_urls("Visit https://example.org/docs", defang_all_urls=False)
        self.assertEqual(url_res.urls_defanged, 0)

    def test_pluggable_detector_interface_works_with_composite_detector(self):
        class CustomNER(PrivacyDetector):
            def detect(self, text: str) -> list[PrivacyFinding]:
                idx = text.find("PERSON_NAME")
                if idx == -1:
                    return []
                return [PrivacyFinding("person", idx, idx + 11, "[REDACTED_PERSON]", "medium", "custom_ner")]

        det = CompositePrivacyDetector([RegexContextualPrivacyDetector(), CustomNER()])
        res = screen_text("Email a@b.invalid belongs to PERSON_NAME.", detector=det)
        self.assertIn("[REDACTED_EMAIL]", res["text"])
        self.assertIn("[REDACTED_PERSON]", res["text"])

    def test_streaming_jsonl_screening_and_cli_gate(self):
        inp = self.root / "in.jsonl"
        out = self.root / "out.jsonl"
        quar = self.root / "quar.jsonl"
        aud = self.root / "aud.jsonl"
        rows = [
            {"text": "Clean educational science paragraph without personal identifiers.", "labels": {}, "source": {"dataset_id": "fineweb-edu", "record_id": "1"}},
            {"text": "Reach support at help@example.invalid for info.", "labels": {}, "source": {"dataset_id": "fineweb-edu", "record_id": "2"}},
            {"text": "Leaked key AKIA1234567890ABCDEF in log.", "labels": {}, "source": {"dataset_id": "fineweb-edu", "record_id": "3"}},
        ]
        inp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        summary = screen_jsonl_stream(inp, out, quar, aud)
        self.assertEqual(summary["kept"], 1)
        self.assertEqual(summary["redacted"], 1)
        self.assertEqual(summary["quarantined"], 1)
        self.assertEqual(len(out.read_text(encoding="utf-8").splitlines()), 2)
        self.assertEqual(len(quar.read_text(encoding="utf-8").splitlines()), 1)

        with patch(
            "sys.argv",
            [
                "scan_privacy.py",
                "--dataset-id",
                "fineweb-edu",
                "--input",
                str(inp),
                "--output",
                str(self.root / "o2.jsonl"),
                "--quarantine",
                str(self.root / "q2.jsonl"),
                "--audit",
                str(self.root / "a2.jsonl"),
            ],
        ):
            with self.assertRaises(PermissionError):
                scan_privacy_main()

        # Phishing corpus remains hard-disabled in preparation.py even after privacy pipeline exists.
        phish_in = self.root / "phish.jsonl"
        phish_in.write_text(
            json.dumps({"text": "Phishing test", "labels": {"class": "phishing"}, "source": {"dataset_id": "phishing-email-curated", "version": "v1"}}) + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(PermissionError):
            prepare_normalized_jsonl(phish_in, self.root / "phish_out", "phishing-email-curated", "classification", source_version="v1")

        _, screened_rec, _ = screen_record(rows[0])
        self.assertTrue(screened_rec["source"]["privacy_screened"])


if __name__ == "__main__":
    unittest.main()
