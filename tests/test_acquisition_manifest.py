import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from data.acquisition_manifest import verify_manifest_for_input


class AcquisitionManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "SMSSpamCollection"
        self.source.write_bytes(b"ham\tHello there\n")
        self.dataset = {
            "id": "uci-sms-spam",
            "source_version_pin": "uci-release-v1",
            "source_file_selection": "SMSSpamCollection",
            "files_manifest_sha256": "",
        }
        source_hash = hashlib.sha256(self.source.read_bytes()).hexdigest()
        manifest = {
            "schema_version": 1,
            "dataset_id": "uci-sms-spam",
            "source_version": "uci-release-v1",
            "source_file_selection": "SMSSpamCollection",
            "files": [
                {
                    "path": "SMSSpamCollection",
                    "size_bytes": self.source.stat().st_size,
                    "sha256": source_hash,
                }
            ],
        }
        self.manifest_path = self.root / "acquisition-manifest.json"
        self.manifest_path.write_text(
            json.dumps(manifest, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self.dataset["files_manifest_sha256"] = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()

    def tearDown(self):
        self.temp.cleanup()

    def test_valid_manifest_and_exact_file_are_accepted(self):
        result = verify_manifest_for_input(
            self.manifest_path,
            self.source,
            self.dataset,
        )
        self.assertEqual(result["path"], "SMSSpamCollection")
        self.assertEqual(result["size_bytes"], self.source.stat().st_size)
        self.assertEqual(
            result["sha256"],
            hashlib.sha256(self.source.read_bytes()).hexdigest(),
        )

    def test_modified_local_input_is_rejected(self):
        self.source.write_bytes(b"ham\tChanged message\n")
        with self.assertRaisesRegex(PermissionError, "SHA-256"):
            verify_manifest_for_input(self.manifest_path, self.source, self.dataset)

    def test_non_object_manifest_root_is_rejected(self):
        self.manifest_path.write_text("[]\\n", encoding="utf-8")
        self.dataset["files_manifest_sha256"] = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()
        with self.assertRaisesRegex(ValueError, "root must be a JSON object"):
            verify_manifest_for_input(self.manifest_path, self.source, self.dataset)

    def test_changed_manifest_is_rejected(self):
        self.manifest_path.write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(PermissionError, "manifest SHA-256"):
            verify_manifest_for_input(self.manifest_path, self.source, self.dataset)

    def test_manifest_for_another_dataset_is_rejected(self):
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["dataset_id"] = "fineweb-edu"
        self.manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
        self.dataset["files_manifest_sha256"] = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()
        with self.assertRaisesRegex(PermissionError, "dataset ID"):
            verify_manifest_for_input(self.manifest_path, self.source, self.dataset)

    def test_manifest_source_version_must_match_registry(self):
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["source_version"] = "another-release"
        self.manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
        self.dataset["files_manifest_sha256"] = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()
        with self.assertRaisesRegex(PermissionError, "source version"):
            verify_manifest_for_input(self.manifest_path, self.source, self.dataset)

    def test_manifest_file_selection_must_match_registry(self):
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["source_file_selection"] = "another-file.tsv"
        self.manifest_path.write_text(json.dumps(manifest) + "\\n", encoding="utf-8")
        self.dataset["files_manifest_sha256"] = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()
        with self.assertRaisesRegex(PermissionError, "file selection"):
            verify_manifest_for_input(self.manifest_path, self.source, self.dataset)

    def test_ambiguous_or_missing_file_entry_is_rejected(self):
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["files"].append(dict(manifest["files"][0]))
        self.manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")
        self.dataset["files_manifest_sha256"] = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()
        with self.assertRaisesRegex(PermissionError, "exactly one"):
            verify_manifest_for_input(self.manifest_path, self.source, self.dataset)


if __name__ == "__main__":
    unittest.main()
