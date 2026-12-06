import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data.retrieval_readers import (
    iter_cisa_kev_records,
    iter_data_gov_in_records,
    iter_nist_nvd_records,
    iter_world_bank_records,
    write_retrieval_jsonl,
)
from scripts.read_retrieval import main as read_retrieval_main


META = {
    "version": "synthetic-retrieval-v1",
    "license_id": "TEST-ONLY",
    "source_url": "https://example.invalid/source",
    "terms_url": "https://example.invalid/terms",
}


class RetrievalReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_cisa_kev_json_and_csv_preserve_cve_and_structured_flag(self):
        kev_json = self.root / "kev.json"
        kev_json.write_text(
            json.dumps({
                "catalogVersion": "2026.12.01",
                "dateReleased": "2026-12-01T00:00:00Z",
                "vulnerabilities": [{
                    "cveID": "CVE-2026-0001",
                    "vendorProject": "ExampleVendor",
                    "product": "ExampleProduct",
                    "vulnerabilityName": "Synthetic Auth Bypass",
                    "dateAdded": "2026-12-01",
                    "shortDescription": "Synthetic test vulnerability description.",
                    "requiredAction": "Apply vendor patch.",
                    "dueDate": "2026-12-22",
                    "knownRansomwareCampaignUse": "Unknown",
                }],
            }),
            encoding="utf-8",
        )
        rows = list(iter_cisa_kev_records(kev_json, META))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["record_type"], "structured_retrieval")
        self.assertTrue(rows[0]["source"]["structured_retrieval_only"])
        self.assertEqual(rows[0]["payload"]["cve_id"], "CVE-2026-0001")

        out = self.root / "kev.retrieval.jsonl"
        self.assertEqual(write_retrieval_jsonl(rows, out), 1)

    def test_nist_nvd_gz_verifies_meta_hash_and_preserves_references_inertly(self):
        nvd_payload = json.dumps({
            "timestamp": "2026-12-01T12:00:00.000",
            "vulnerabilities": [{
                "cve": {
                    "id": "CVE-2026-4242",
                    "sourceIdentifier": "cve@example.invalid",
                    "published": "2026-11-15T10:00:00.000",
                    "lastModified": "2026-12-01T10:00:00.000",
                    "vulnStatus": "Analyzed",
                    "descriptions": [{"lang": "en", "value": "Synthetic NVD entry."}],
                    "references": [{"url": "https://example.invalid/advisory", "source": "vendor"}],
                }
            }],
        }).encode("utf-8")
        gz_path = self.root / "nvdcve-2.0.json.gz"
        gz_path.write_bytes(gzip.compress(nvd_payload))
        meta_path = self.root / "nvdcve-2.0.meta"
        meta_path.write_text(
            f"lastModifiedDate:2026-12-01T12:00:00-00:00\n"
            f"sha256:{hashlib.sha256(nvd_payload).hexdigest()}\n",
            encoding="utf-8",
        )
        rows = list(iter_nist_nvd_records(gz_path, META, meta_path=meta_path))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["payload"]["cve_id"], "CVE-2026-4242")

        meta_path.write_text("sha256:" + ("0" * 64) + "\n", encoding="utf-8")
        with self.assertRaises(PermissionError):
            list(iter_nist_nvd_records(gz_path, META, meta_path=meta_path))

    def test_data_gov_in_and_world_bank_preserve_units_and_missing_values(self):
        gov_csv = self.root / "rbi_series.csv"
        gov_csv.write_text("state,year,value\nMaharashtra,2025,100\n", encoding="utf-8")
        gov_rows = list(
            iter_data_gov_in_records(
                gov_csv,
                META,
                dataset_id_pin="ds-01",
                resource_id_pin="res-09",
                publisher="Ministry Example",
                revision_date="2026-01-15",
                unit="INR crore",
            )
        )
        self.assertEqual(gov_rows[0]["payload"]["resource_id"], "res-09")
        self.assertEqual(gov_rows[0]["payload"]["unit"], "INR crore")

        wb_json = self.root / "wb.json"
        wb_json.write_text(
            json.dumps([
                {"page": 1},
                [
                    {"indicator": {"id": "NY.GDP.MKTP.CD"}, "countryiso3code": "IND", "date": "2024", "value": 0},
                    {"indicator": {"id": "NY.GDP.MKTP.CD"}, "countryiso3code": "IND", "date": "2025", "value": None},
                ],
            ]),
            encoding="utf-8",
        )
        wb_rows = list(
            iter_world_bank_records(
                wb_json,
                META,
                indicator_id="NY.GDP.MKTP.CD",
                unit="current US$",
                retrieved_at="2026-12-01T00:00:00Z",
            )
        )
        self.assertEqual(wb_rows[0]["payload"]["value"], 0.0)
        self.assertIsNone(wb_rows[1]["payload"]["value"])

    def test_retrieval_cli_blocks_unapproved_registry_entries(self):
        with patch(
            "sys.argv",
            [
                "read_retrieval.py",
                "--dataset-id",
                "cisa-kev",
                "--input",
                str(self.root / "missing.json"),
                "--manifest",
                str(self.root / "missing-manifest.json"),
                "--output",
                str(self.root / "out.jsonl"),
            ],
        ):
            with self.assertRaises(PermissionError):
                read_retrieval_main()


if __name__ == "__main__":
    unittest.main()
