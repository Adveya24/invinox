import json
import tempfile
import unittest
from pathlib import Path

from data.registry import load_registry, require_approved_dataset, require_ingestion_authorized


def valid_record():
    return {
        "id": "example",
        "name": "Example dataset",
        "status": "candidate",
        "license_review_status": "cleared",
        "license_review_note": "Rights checked against the publisher terms.",
        "license_evidence_url": "https://example.org/licence",
        "acquisition_status": "acquired",
        "download_status": "acquired",
        "source_version_pin": "release-2026-01",
        "source_file_selection": "example.json",
        "files_manifest_uri": "gs://example/manifests/example.json",
        "files_manifest_sha256": "a" * 64,
        "ingestion_status": "ingested",
        "ingestion_manifest_sha256": "b" * 64,
        "processing_audit_note": "Deduplication and split audit completed.",
        "training_status": "approved",
        "training_approval_note": "User approved training use after audit."
    }


class DatasetRegistryGateTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "registry.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_record(self, record):
        self.path.write_text(
            json.dumps({"schema_version": 1, "datasets": [record]}),
            encoding="utf-8"
        )

    def test_candidate_is_not_training_approved(self):
        record = valid_record()
        record["training_status"] = "not_approved"
        self.write_record(record)
        with self.assertRaises(PermissionError):
            require_approved_dataset("example", self.path)

    def test_missing_rights_clearance_blocks_training(self):
        record = valid_record()
        record["license_review_status"] = "pending"
        self.write_record(record)
        with self.assertRaises(PermissionError):
            require_approved_dataset("example", self.path)

    def test_missing_acquisition_blocks_training(self):
        record = valid_record()
        record["acquisition_status"] = "not_authorized"
        self.write_record(record)
        with self.assertRaises(PermissionError):
            require_approved_dataset("example", self.path)

    def test_missing_ingestion_blocks_training(self):
        record = valid_record()
        record["ingestion_status"] = "authorized"
        self.write_record(record)
        with self.assertRaises(PermissionError):
            require_approved_dataset("example", self.path)

    def test_missing_manifest_hash_blocks_training(self):
        record = valid_record()
        record["files_manifest_sha256"] = None
        self.write_record(record)
        with self.assertRaises(PermissionError):
            require_approved_dataset("example", self.path)

    def test_fully_approved_dataset_passes(self):
        self.write_record(valid_record())
        result = require_approved_dataset("example", self.path)
        self.assertEqual(result["id"], "example")

    def test_duplicate_ids_are_rejected(self):
        record = valid_record()
        self.path.write_text(
            json.dumps({"schema_version": 1, "datasets": [record, record]}),
            encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            require_approved_dataset("example", self.path)

    def test_repo_registry_keeps_all_eleven_candidates_unapproved(self):
        registry = load_registry()
        self.assertEqual(len(registry["datasets"]), 11)
        for item in registry["datasets"]:
            self.assertEqual(item["status"], "candidate")
            self.assertEqual(item["license_review_status"], "pending")
            self.assertEqual(item["acquisition_status"], "not_authorized")
            self.assertEqual(item["download_status"], "not_downloaded")
            self.assertEqual(item["ingestion_status"], "not_approved")
            self.assertEqual(item["training_status"], "not_approved")
            with self.assertRaises(PermissionError):
                require_ingestion_authorized(item["id"])
            with self.assertRaises(PermissionError):
                require_approved_dataset(item["id"])


if __name__ == "__main__":
    unittest.main()
