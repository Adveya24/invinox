import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

from data.preparation import prepare_normalized_jsonl, detect_script
from data.raw_readers import iter_uci_sms_tsv, write_canonical_jsonl
from data.registry import require_ingestion_authorized
from scripts.prepare_dataset import main as prepare_dataset_main


def record(dataset_id, text, version="release-1", labels=None):
    return {
        "text": text,
        "labels": labels or {},
        "source": {
            "dataset_id": dataset_id,
            "record_id": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "version": version,
            "license_id": "TEST-ONLY",
        },
    }


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input = self.root / "input.jsonl"
        self.output = self.root / "out"

    def tearDown(self):
        self.temp.cleanup()

    def write_records(self, records, malformed=False):
        with self.input.open("w", encoding="utf-8") as handle:
            for item in records:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            if malformed:
                handle.write("{this is not json}\n")

    def test_script_detection_is_only_a_script_hint(self):
        self.assertEqual(detect_script("नमस्ते दुनिया"), "Devanagari")
        self.assertEqual(detect_script("Hello world"), "Latin")

    def test_classifier_pipeline_deduplicates_and_splits(self):
        dataset_id = "uci-sms-spam"
        rows = []
        for i in range(20):
            label = "spam" if i < 10 else "ham"
            rows.append(record(dataset_id, f"SMS example number {i} for class {label}", labels={"class": label}))
        rows.append(rows[0])
        self.write_records(rows, malformed=True)
        result = prepare_normalized_jsonl(
            self.input, self.output, dataset_id, "classification",
            source_version="release-1",
        )
        self.assertEqual(result["input_records"], 22)
        self.assertEqual(result["duplicates"], 1)
        self.assertEqual(result["malformed"], 1)
        self.assertEqual(result["accepted_unique"], 20)
        self.assertGreater(result["split_counts"]["train"], 0)
        self.assertGreater(result["split_counts"]["validation"], 0)
        self.assertGreater(result["split_counts"]["test"], 0)
        self.assertTrue((self.output / "preparation_manifest.json").is_file())

    def test_pretraining_rejects_labels(self):
        self.write_records([
            record("fineweb-edu", "This is a sufficiently long educational document used as a test record.", labels={"class": "spam"})
        ])
        result = prepare_normalized_jsonl(
            self.input, self.output, "fineweb-edu", "pretraining",
            source_version="release-1",
        )
        self.assertEqual(result["accepted_unique"], 0)
        self.assertEqual(result["rejection_reasons"]["labels_not_allowed_in_pretraining"], 1)

    def test_structured_retrieval_cannot_be_flattened(self):
        self.write_records([record("nist-nvd", "CVE record")])
        with self.assertRaises(ValueError):
            prepare_normalized_jsonl(
                self.input, self.output, "nist-nvd", "pretraining",
                source_version="release-1",
            )

    def test_raw_wikitext_cannot_enter_pretraining_before_rendering(self):
        item = record(
            "wikipedia-dumps",
            "This is a sufficiently long placeholder for a raw wikitext reader test.",
        )
        item["source"]["text_state"] = "raw_wikitext"
        self.write_records([item])
        result = prepare_normalized_jsonl(
            self.input, self.output, "wikipedia-dumps", "pretraining",
            source_version="release-1",
        )
        self.assertEqual(result["accepted_unique"], 0)
        self.assertEqual(result["rejection_reasons"]["source_text_not_training_ready"], 1)

    def test_classifier_dataset_cannot_be_used_for_pretraining(self):
        self.write_records([record("uci-sms-spam", "spam text")])
        with self.assertRaises(PermissionError):
            prepare_normalized_jsonl(
                self.input, self.output, "uci-sms-spam", "pretraining",
                source_version="release-1",
            )

    def test_version_mismatch_is_rejected(self):
        self.write_records([record("fineweb-edu", "This is a sufficiently long educational document used as a test record.", version="old-release")])
        result = prepare_normalized_jsonl(
            self.input, self.output, "fineweb-edu", "pretraining",
            source_version="release-1",
        )
        self.assertEqual(result["accepted_unique"], 0)
        self.assertEqual(result["rejection_reasons"]["source_version_mismatch"], 1)

    def test_local_cli_gate_requires_all_ingestion_approvals(self):
        with self.assertRaises(PermissionError):
            require_ingestion_authorized("fineweb-edu")

    def test_language_labels_remain_separate_for_classification(self):
        self.write_records([
            record("uci-sms-spam", "ನಮಸ್ಕಾರ ಕುಳಿತಿರಿ", labels={"class": "ham"})
        ])
        result = prepare_normalized_jsonl(
            self.input, self.output, "uci-sms-spam", "classification",
            source_version="release-1",
        )
        self.assertEqual(result["script_counts"].get("Kannada"), 1)


    def test_conflicting_labels_for_same_text_are_quarantined(self):
        dataset_id = "uci-sms-spam"
        same_text = "This exact message appears with conflicting labels"
        self.write_records([
            record(dataset_id, same_text, labels={"class": "spam"}),
            record(dataset_id, same_text, labels={"class": "ham"}),
            record(dataset_id, "A different legitimate message", labels={"class": "ham"}),
        ])
        result = prepare_normalized_jsonl(
            self.input, self.output, dataset_id, "classification",
            source_version="release-1",
        )
        self.assertEqual(result["conflicting_duplicate_labels"], 1)
        self.assertEqual(result["accepted_unique"], 1)
        self.assertEqual(sum(result["split_counts"].values()), 1)

    def test_pretraining_text_requires_minimum_quality(self):
        self.write_records([
            record("fineweb-edu", "!!! ??? ### " * 20),
            record("fineweb-edu", "This is a valid educational paragraph long enough for the test pipeline. " * 3),
        ])
        result = prepare_normalized_jsonl(
            self.input, self.output, "fineweb-edu", "pretraining",
            source_version="release-1",
        )
        self.assertEqual(result["accepted_unique"], 1)
        self.assertEqual(result["rejection_reasons"]["low_alphanumeric_ratio"], 1)

    def test_unrendered_wikipedia_without_text_state_is_also_rejected(self):
        item = record(
            "wikipedia-dumps",
            "This Wikipedia record omitted text_state and must fail closed before pretraining.",
        )
        self.write_records([item])
        result = prepare_normalized_jsonl(
            self.input, self.output, "wikipedia-dumps", "pretraining",
            source_version="release-1",
        )
        self.assertEqual(result["accepted_unique"], 0)
        self.assertEqual(result["rejection_reasons"]["source_text_not_training_ready"], 1)

    def test_phishing_email_processing_is_disabled_until_privacy_pipeline_exists(self):
        self.write_records([
            record("phishing-email-curated", "Suspicious email text", labels={"class": "phishing"})
        ])
        with self.assertRaisesRegex(PermissionError, "privacy detection/redaction"):
            prepare_normalized_jsonl(
                self.input, self.output, "phishing-email-curated", "classification",
                source_version="release-1",
            )

    def test_uci_sms_reader_to_preparation_integration(self):
        tsv = self.root / "SMSSpamCollection"
        tsv.write_text(
            "ham\tHey are we still meeting at 6pm?\n"
            "ham\tI will call you back later today.\n"
            "spam\tURGENT! Win a free voucher now\n"
            "spam\tClaim your exclusive prize code\n",
            encoding="utf-8",
        )
        metadata = {
            "version": "uci-v1",
            "license_id": "CC BY 4.0",
            "source_url": "https://example.invalid/uci",
            "terms_url": "https://example.invalid/terms",
        }
        canonical = self.root / "sms.canonical.jsonl"
        write_canonical_jsonl(iter_uci_sms_tsv(tsv, metadata), canonical)
        stats = prepare_normalized_jsonl(
            canonical, self.output, "uci-sms-spam", "classification",
            source_version="uci-v1",
        )
        self.assertEqual(stats["accepted_unique"], 4)
        self.assertEqual(sum(stats["split_counts"].values()), 4)
        self.assertEqual(stats["language_counts"], {"en": 4})

    def test_prepare_dataset_cli_checks_registry_gate(self):
        with patch(
            "sys.argv",
            [
                "prepare_dataset.py",
                "--dataset-id",
                "fineweb-edu",
                "--purpose",
                "pretraining",
                "--input",
                str(self.input),
                "--output-dir",
                str(self.output),
            ],
        ):
            with self.assertRaises(PermissionError):
                prepare_dataset_main()


if __name__ == "__main__":
    unittest.main()
