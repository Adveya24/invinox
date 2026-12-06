import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PYARROW_AVAILABLE = importlib.util.find_spec("pyarrow") is not None

from data.preparation import prepare_normalized_jsonl
from data.raw_readers import iter_fineweb_edu_parquet, write_canonical_jsonl
from data.source_adapters import validate_source_record
from scripts.read_dataset import main as read_dataset_main


METADATA = {
    "version": "synthetic-fineweb-fixture-v1",
    "license_id": "TEST-ONLY",
    "source_url": "https://example.invalid/fineweb-fixture",
    "terms_url": "https://example.invalid/terms",
}


class FakeSchema:
    def __init__(self, names):
        self.names = names


class FakeBatch:
    def __init__(self, rows):
        self.rows = rows

    def to_pylist(self):
        return self.rows


class FakeParquetFile:
    def __init__(self, _path, rows=None, columns=None):
        self.schema_arrow = FakeSchema(columns or [
            "text", "id", "url", "date", "language",
            "language_score", "score", "token_count",
        ])
        self.rows = rows if rows is not None else [
            {
                "text": "A synthetic educational text record for testing.",
                "id": "row-001",
                "url": "https://example.invalid/article",
                "date": "2024-01-01",
                "language": "en",
                "language_score": 0.98,
                "score": 3.5,
                "token_count": 9,
            },
            {
                "text": "A second synthetic educational text record.",
                "id": None,
                "url": None,
                "date": None,
                "language": "hi",
                "language_score": None,
                "score": None,
                "token_count": None,
            },
        ]
        self.columns_requested = None
        self.batch_size_requested = None
        self.batch_calls = 0

    def iter_batches(self, *, batch_size, columns, use_threads):
        self.batch_size_requested = batch_size
        self.columns_requested = columns
        self.use_threads = use_threads
        for start in range(0, len(self.rows), batch_size):
            self.batch_calls += 1
            yield FakeBatch(self.rows[start:start + batch_size])


class FakeParquetModule:
    def __init__(self, parquet_file):
        self.parquet_file = parquet_file
        self.opened_path = None

    def ParquetFile(self, path):
        self.opened_path = str(path)
        return self.parquet_file


class FineWebParquetReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "synthetic.parquet"
        self.path.write_bytes(b"synthetic parquet placeholder")

    def tearDown(self):
        self.temp.cleanup()

    def test_reads_records_in_batches_and_preserves_metadata(self):
        fake_file = FakeParquetFile(self.path)
        fake_module = FakeParquetModule(fake_file)

        with patch("data.raw_readers._load_pyarrow_parquet", return_value=fake_module):
            rows = list(
                iter_fineweb_edu_parquet(
                    self.path,
                    METADATA,
                    batch_size=1,
                )
            )

        self.assertEqual(len(rows), 2)
        self.assertEqual(fake_file.batch_calls, 2)
        self.assertEqual(rows[0]["text"], fake_file.rows[0]["text"])
        self.assertEqual(rows[0]["labels"], {})
        self.assertEqual(rows[0]["source"]["dataset_id"], "fineweb-edu")
        self.assertEqual(rows[0]["source"]["record_id"], "row-001")
        self.assertEqual(rows[0]["source"]["document_url"], "https://example.invalid/article")
        self.assertEqual(rows[0]["source"]["source_url"], "https://example.invalid/article")
        self.assertEqual(rows[0]["source"]["catalog_source_url"], METADATA["source_url"])
        self.assertEqual(rows[0]["source"]["language"], "en")
        self.assertEqual(rows[0]["source"]["educational_score"], 3.5)
        self.assertEqual(rows[0]["source"]["token_count"], 9)
        self.assertEqual(rows[1]["source"]["record_id"], "row:1")
        self.assertEqual(rows[1]["source"]["source_url"], METADATA["source_url"])
        self.assertEqual(fake_file.batch_size_requested, 1)
        self.assertEqual(
            fake_file.columns_requested,
            ["text", "id", "url", "date", "language", "language_score", "score", "token_count"],
        )
        self.assertTrue(fake_file.use_threads)

    def test_reads_only_allowlisted_columns_present_in_shard(self):
        fake_file = FakeParquetFile(
            self.path,
            rows=[{"text": "Synthetic text"}],
            columns=["text", "private_blob", "url"],
        )
        fake_module = FakeParquetModule(fake_file)

        with patch("data.raw_readers._load_pyarrow_parquet", return_value=fake_module):
            rows = list(iter_fineweb_edu_parquet(self.path, METADATA))

        self.assertEqual(rows[0]["text"], "Synthetic text")
        self.assertEqual(fake_file.columns_requested, ["text", "url"])
        self.assertNotIn("private_blob", fake_file.columns_requested)

    def test_skips_null_and_empty_text_while_preserving_row_index_and_fallback_urls(self):
        fake_file = FakeParquetFile(
            self.path,
            rows=[
                {"text": None, "id": "skip-0", "url": "https://example.invalid/0"},
                {"text": "", "id": "skip-1", "url": ""},
                {"text": "   \t\n  ", "id": "skip-2", "url": "   "},
                {"text": "Valid fourth row.", "id": "  ", "url": "   ", "language": "  ", "score": {"nested": 1}},
            ],
            columns=["text", "id", "url", "language", "score"],
        )
        fake_module = FakeParquetModule(fake_file)

        with patch("data.raw_readers._load_pyarrow_parquet", return_value=fake_module):
            rows = list(iter_fineweb_edu_parquet(self.path, METADATA, batch_size=2))

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["text"], "Valid fourth row.")
        self.assertEqual(rows[0]["source"]["record_id"], "row:3")
        self.assertIsNone(rows[0]["source"]["document_url"])
        self.assertEqual(rows[0]["source"]["source_url"], METADATA["source_url"])
        self.assertIsNone(rows[0]["source"]["language"])
        self.assertIsNone(rows[0]["source"]["educational_score"])
        valid, errors = validate_source_record("fineweb-edu", rows[0])
        self.assertTrue(valid, errors)

    def test_missing_text_column_is_rejected(self):
        fake_file = FakeParquetFile(
            self.path,
            rows=[{"body": "Not the expected schema"}],
            columns=["body", "url"],
        )
        fake_module = FakeParquetModule(fake_file)

        with patch("data.raw_readers._load_pyarrow_parquet", return_value=fake_module):
            with self.assertRaisesRegex(ValueError, "missing required 'text' column"):
                list(iter_fineweb_edu_parquet(self.path, METADATA))

    def test_non_string_text_value_is_rejected(self):
        fake_file = FakeParquetFile(
            self.path,
            rows=[{"text": 123}],
            columns=["text"],
        )
        fake_module = FakeParquetModule(fake_file)

        with patch("data.raw_readers._load_pyarrow_parquet", return_value=fake_module):
            with self.assertRaisesRegex(ValueError, "row 0 is not a string"):
                list(iter_fineweb_edu_parquet(self.path, METADATA))

    def test_invalid_batch_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            list(iter_fineweb_edu_parquet(self.path, METADATA, batch_size=0))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            list(iter_fineweb_edu_parquet(self.path, METADATA, batch_size=True))

    def test_missing_local_file_is_rejected_before_parquet_open(self):
        with self.assertRaises(FileNotFoundError):
            list(iter_fineweb_edu_parquet(self.path / "missing.parquet", METADATA))

    def test_missing_source_metadata_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "version"):
            list(iter_fineweb_edu_parquet(self.path, {"license_id": "TEST"}))

    @unittest.skipUnless(PYARROW_AVAILABLE, "Install requirements-parquet.txt for the real Parquet integration fixture")
    def test_reads_a_synthetic_parquet_file_with_pyarrow(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        source = self.path.with_name("synthetic-real.parquet")
        table = pa.table(
            {
                "text": [
                    "Synthetic Parquet article one with enough text.",
                    None,
                    "",
                    "   ",
                    "Synthetic Parquet article five with enough text.",
                ],
                "id": ["fixture-1", "fixture-2", "fixture-3", "fixture-4", "fixture-5"],
                "url": [
                    "https://example.invalid/one",
                    None,
                    "",
                    None,
                    "https://example.invalid/five",
                ],
                "language": ["en", "en", "en", "en", "hi"],
                "score": [3.0, 1.0, 1.0, 1.0, 2.5],
                "token_count": [10, 0, 0, 0, 11],
            }
        )
        pq.write_table(table, source)

        rows = list(iter_fineweb_edu_parquet(source, METADATA, batch_size=2))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["source"]["record_id"], "fixture-1")
        self.assertEqual(rows[0]["source"]["educational_score"], 3.0)
        self.assertEqual(rows[1]["source"]["record_id"], "fixture-5")
        self.assertEqual(rows[1]["source"]["language"], "hi")

    @unittest.skipUnless(PYARROW_AVAILABLE, "Install requirements-parquet.txt for the real Parquet integration fixture")
    def test_real_parquet_missing_metadata_columns_and_unexpected_types(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        minimal = self.path.with_name("minimal.parquet")
        pq.write_table(pa.table({"text": ["Minimal text only row for testing."]}), minimal)
        rows = list(iter_fineweb_edu_parquet(minimal, METADATA, batch_size=1))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"]["record_id"], "row:0")
        self.assertIsNone(rows[0]["source"]["language"])
        self.assertEqual(rows[0]["source"]["source_url"], METADATA["source_url"])

        bad_type = self.path.with_name("bad-type.parquet")
        pq.write_table(pa.table({"text": pa.array([], type=pa.int64())}), bad_type)
        with self.assertRaisesRegex(ValueError, "string Arrow type"):
            list(iter_fineweb_edu_parquet(bad_type, METADATA))

        malformed = self.path.with_name("corrupt.parquet")
        malformed.write_bytes(b"not a valid parquet file")
        with self.assertRaises(ValueError):
            list(iter_fineweb_edu_parquet(malformed, METADATA))

    @unittest.skipUnless(PYARROW_AVAILABLE, "Install requirements-parquet.txt for the real Parquet integration fixture")
    def test_fineweb_reader_to_preparation_and_cli_gate_integration(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        root = Path(self.temp.name)
        shard = root / "fineweb-sample.parquet"
        long_one = (
            "Synthetic educational science lesson explaining how photosynthesis "
            "converts sunlight, water, and carbon dioxide into glucose and oxygen."
        )
        long_two = (
            "Synthetic mathematics article explaining linear algebra, eigenvalues, "
            "and orthogonal projections in finite-dimensional vector spaces."
        )
        pq.write_table(
            pa.table(
                {
                    "text": [long_one, None, "", long_two],
                    "id": ["fw-1", "fw-null", "fw-empty", "fw-2"],
                    "url": ["https://example.invalid/1", None, None, "https://example.invalid/2"],
                    "language": ["en", "en", "en", "en"],
                    "score": [4.2, 0.0, 0.0, 3.8],
                }
            ),
            shard,
        )

        # CLI gate must block before opening input when dataset is unapproved in default registry.
        canonical_out = root / "fineweb.canonical.jsonl"
        manifest_path = root / "manifest.json"
        with patch(
            "sys.argv",
            [
                "read_dataset.py",
                "--dataset-id",
                "fineweb-edu",
                "--input",
                str(shard),
                "--manifest",
                str(manifest_path),
                "--output",
                str(canonical_out),
            ],
        ):
            with self.assertRaises(PermissionError):
                read_dataset_main()
        self.assertFalse(canonical_out.exists())

        # With an isolated, approved registry fixture and matching acquisition manifest, CLI runs offline.
        shard_bytes = shard.read_bytes()
        manifest_obj = {
            "schema_version": 1,
            "dataset_id": "fineweb-edu",
            "source_version": "synthetic-fineweb-fixture-v1",
            "source_file_selection": "fineweb-sample.parquet",
            "files": [
                {
                    "path": "fineweb-sample.parquet",
                    "size_bytes": len(shard_bytes),
                    "sha256": hashlib.sha256(shard_bytes).hexdigest(),
                }
            ],
        }
        manifest_path.write_text(json.dumps(manifest_obj) + "\n", encoding="utf-8")
        approved_item = {
            "id": "fineweb-edu",
            "status": "candidate",
            "license_review_status": "cleared",
            "license_review_note": "Synthetic test only",
            "license_evidence_url": "https://example.invalid/license",
            "acquisition_status": "acquired",
            "download_status": "acquired",
            "ingestion_status": "authorized",
            "source_version_pin": "synthetic-fineweb-fixture-v1",
            "source_file_selection": "fineweb-sample.parquet",
            "source_url": "https://example.invalid/fineweb",
            "terms_url": "https://example.invalid/terms",
            "license_id": "TEST-ONLY",
            "files_manifest_uri": str(manifest_path),
            "files_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        }
        with patch("scripts.read_dataset.require_ingestion_authorized", return_value=approved_item):
            with patch(
                "sys.argv",
                [
                    "read_dataset.py",
                    "--dataset-id",
                    "fineweb-edu",
                    "--input",
                    str(shard),
                    "--manifest",
                    str(manifest_path),
                    "--output",
                    str(canonical_out),
                    "--parquet-batch-size",
                    "2",
                ],
            ):
                read_dataset_main()

        self.assertTrue(canonical_out.is_file())
        prepared_dir = root / "prepared"
        stats = prepare_normalized_jsonl(
            canonical_out,
            prepared_dir,
            "fineweb-edu",
            "pretraining",
            source_version="synthetic-fineweb-fixture-v1",
        )
        self.assertEqual(stats["input_records"], 2)
        self.assertEqual(stats["accepted_unique"], 2)
        self.assertEqual(stats["rejected"], 0)
        self.assertEqual(stats["language_counts"], {"en": 2})


if __name__ == "__main__":
    unittest.main()
