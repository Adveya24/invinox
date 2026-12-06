import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PYARROW_AVAILABLE = importlib.util.find_spec('pyarrow') is not None

from data.raw_readers import iter_fineweb_edu_parquet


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
        self.rows = rows or [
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

    def iter_batches(self, *, batch_size, columns, use_threads):
        self.batch_size_requested = batch_size
        self.columns_requested = columns
        self.use_threads = use_threads
        for start in range(0, len(self.rows), batch_size):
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

    def test_missing_local_file_is_rejected_before_parquet_open(self):
        with self.assertRaises(FileNotFoundError):
            list(iter_fineweb_edu_parquet(self.path / "missing.parquet", METADATA))


    @unittest.skipUnless(PYARROW_AVAILABLE, "Install requirements-parquet.txt for the real Parquet integration fixture")
    def test_reads_a_synthetic_parquet_file_with_pyarrow(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        source = self.path.with_name("synthetic-real.parquet")
        table = pa.table(
            {
                "text": ["Synthetic Parquet article one.", "Synthetic Parquet article two."],
                "id": ["fixture-1", "fixture-2"],
                "url": ["https://example.invalid/one", "https://example.invalid/two"],
                "language": ["en", "hi"],
                "score": [3.0, 2.5],
            }
        )
        pq.write_table(table, source)

        rows = list(iter_fineweb_edu_parquet(source, METADATA, batch_size=1))

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["source"]["record_id"], "fixture-1")
        self.assertEqual(rows[0]["source"]["educational_score"], 3.0)
        self.assertEqual(rows[1]["source"]["language"], "hi")

    def test_missing_source_metadata_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "version"):
            list(iter_fineweb_edu_parquet(self.path, {"license_id": "TEST"}))


if __name__ == "__main__":
    unittest.main()
