import bz2
import gzip
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PYARROW_AVAILABLE = importlib.util.find_spec("pyarrow") is not None

from data.preparation import prepare_normalized_jsonl
from data.raw_readers import (
    IndicCorpV2SchemaConfig,
    iter_indiccorp_v2,
    write_canonical_jsonl,
)
from data.source_adapters import validate_source_record
from scripts.read_dataset import main as read_dataset_main


INDIC_METADATA = {
    "version": "synthetic-indiccorp-v2-commit-abc123",
    "license_id": "TEST-ONLY-CC0-FIXTURE",
    "source_url": "https://example.invalid/indiccorp-v2",
    "terms_url": "https://example.invalid/terms",
}


class IndicCorpV2ReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_reads_txt_lines_across_multiple_indian_languages_without_merging(self):
        hi_file = self.root / "hi-1.txt"
        mr_file = self.root / "mr.txt"
        ta_file = self.root / "ta.txt.gz"

        hi_file.write_text(
            "भारत में विज्ञान और प्रौद्योगिकी का इतिहास अत्यंत समृद्ध है।\n\n"
            "गंगा नदी हिमालय से निकलकर बंगाल की खाड़ी में मिलती है।\n",
            encoding="utf-8",
        )
        mr_file.write_text(
            "मराठी ही भारतातील एक समृद्ध आणि प्राचीन भाषा आहे.\n"
            "सह्याद्रीच्या रांगा महाराष्ट्राच्या पश्चिमेस पसरलेल्या आहेत.\n",
            encoding="utf-8",
        )
        with gzip.open(ta_file, "wt", encoding="utf-8") as handle:
            handle.write("தமிழ் இலக்கியம் மிகவும் தொன்மையான பாரம்பரியத்தைக் கொண்டுள்ளது.\n")

        hi_rows = list(
            iter_indiccorp_v2(
                hi_file,
                INDIC_METADATA,
                IndicCorpV2SchemaConfig(source_format="txt_lines", language="hin_Deva", batch_size=1),
            )
        )
        mr_rows = list(
            iter_indiccorp_v2(
                mr_file,
                INDIC_METADATA,
                IndicCorpV2SchemaConfig(source_format="txt_lines", language="mr", batch_size=2),
            )
        )
        ta_rows = list(
            iter_indiccorp_v2(
                ta_file,
                INDIC_METADATA,
                IndicCorpV2SchemaConfig(source_format="txt_lines", language="tam_Taml", batch_size=2),
            )
        )

        self.assertEqual(len(hi_rows), 2)
        self.assertEqual(hi_rows[0]["source"]["language"], "hi")
        self.assertEqual(hi_rows[0]["source"]["source_split"], "hin_Deva")
        self.assertEqual(hi_rows[0]["source"]["record_id"], "hi:line:1")
        self.assertEqual(hi_rows[1]["source"]["record_id"], "hi:line:3")
        self.assertEqual(hi_rows[0]["source"]["release_series"], "IndicCorpV2")

        self.assertEqual(len(mr_rows), 2)
        self.assertEqual(mr_rows[0]["source"]["language"], "mr")
        self.assertEqual(mr_rows[0]["source"]["source_split"], "mar_Deva")

        self.assertEqual(len(ta_rows), 1)
        self.assertEqual(ta_rows[0]["source"]["language"], "ta")
        self.assertEqual(ta_rows[0]["source"]["source_split"], "tam_Taml")

        for item in hi_rows + mr_rows + ta_rows:
            valid, errors = validate_source_record("indiccorp-v2", item)
            self.assertTrue(valid, errors)

    def test_reads_txt_paragraphs_preserving_multiline_documents(self):
        bn_file = self.root / "bn.txt"
        bn_file.write_text(
            "প্রথম অনুচ্ছেদের প্রথম লাইন।\nপ্রথম অনুচ্ছেদের দ্বিতীয় লাইন।\n\n"
            "দ্বিতীয় অনুচ্ছেদ বাংলা ভাষায় লিখিত একটি নমুনা দলিল।\n",
            encoding="utf-8",
        )

        rows = list(
            iter_indiccorp_v2(
                bn_file,
                INDIC_METADATA,
                IndicCorpV2SchemaConfig(source_format="txt_paragraphs", language="ben_Beng", batch_size=1),
            )
        )
        self.assertEqual(len(rows), 2)
        self.assertIn("\n", rows[0]["text"])
        self.assertEqual(rows[0]["source"]["record_id"], "bn:doc:1")
        self.assertEqual(rows[1]["source"]["record_id"], "bn:doc:2")
        self.assertEqual(rows[0]["source"]["language"], "bn")

    def test_reads_jsonl_with_explicit_schema_and_bzip2(self):
        te_file = self.root / "tel_Telu.jsonl.bz2"
        payload = "\n".join([
            json.dumps({"doc_id": "te-100", "content": "తెలుగు భాష ద్రావిడ భాషా కుటుంబానికి చెందినది.", "lang": "tel_Telu"}, ensure_ascii=False),
            json.dumps({"doc_id": "te-101", "content": "హైదరాబాద్ తెలంగాణ రాష్ట్ర రాజధాని నగరం.", "lang": "te"}, ensure_ascii=False),
        ]) + "\n"
        te_file.write_bytes(bz2.compress(payload.encode("utf-8")))

        rows = list(
            iter_indiccorp_v2(
                te_file,
                INDIC_METADATA,
                IndicCorpV2SchemaConfig(
                    source_format="jsonl",
                    language="te",
                    text_field="content",
                    id_field="doc_id",
                    language_field="lang",
                    batch_size=1,
                ),
            )
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["source"]["record_id"], "te-100")
        self.assertEqual(rows[0]["source"]["language"], "te")
        self.assertEqual(rows[0]["source"]["source_split"], "tel_Telu")

    def test_rejects_mixed_language_rows_unsupported_format_and_unknown_language(self):
        mixed_file = self.root / "mixed.jsonl"
        mixed_file.write_text(
            json.dumps({"text": "मराठी वाक्य", "language": "mr"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "does not match configured language"):
            list(
                iter_indiccorp_v2(
                    mixed_file,
                    INDIC_METADATA,
                    IndicCorpV2SchemaConfig(
                        source_format="jsonl",
                        language="hi",
                        language_field="language",
                    ),
                )
            )

        with self.assertRaisesRegex(ValueError, "Unsupported IndicCorpV2 source_format"):
            list(
                iter_indiccorp_v2(
                    mixed_file,
                    INDIC_METADATA,
                    IndicCorpV2SchemaConfig(source_format="auto", language="hi"),
                )
            )

        with self.assertRaisesRegex(ValueError, "Unsupported IndicCorpV2 language"):
            list(
                iter_indiccorp_v2(
                    mixed_file,
                    INDIC_METADATA,
                    IndicCorpV2SchemaConfig(source_format="jsonl", language="xx-unknown"),
                )
            )

        for unsupported_alias in ("eng_Latn", "sat_Olck"):
            with self.assertRaisesRegex(ValueError, "Unsupported IndicCorpV2 language"):
                list(
                    iter_indiccorp_v2(
                        mixed_file,
                        INDIC_METADATA,
                        IndicCorpV2SchemaConfig(source_format="jsonl", language=unsupported_alias),
                    )
                )

        santhali_file = self.root / "sat.txt"
        santhali_file.write_text("ᱥᱟᱱᱛᱟᱲᱤ ᱯᱟᱹᱨᱥᱤ ᱨᱮᱱᱟᱜ ᱥᱟンプル ᱚᱞ।\n", encoding="utf-8")
        sat_rows = list(
            iter_indiccorp_v2(
                santhali_file,
                INDIC_METADATA,
                IndicCorpV2SchemaConfig(source_format="txt_lines", language="santhali"),
            )
        )
        self.assertEqual(sat_rows[0]["source"]["language"], "sat")
        self.assertEqual(sat_rows[0]["source"]["source_split"], "santhali")

        with self.assertRaisesRegex(ValueError, "conflicts with language"):
            list(
                iter_indiccorp_v2(
                    mixed_file,
                    INDIC_METADATA,
                    IndicCorpV2SchemaConfig(
                        source_format="jsonl",
                        language="hi",
                        split_name="mar_Deva",
                    ),
                )
            )

    @unittest.skipUnless(PYARROW_AVAILABLE, "Install requirements-parquet.txt for Parquet IndicCorpV2 tests")
    def test_reads_indiccorp_v2_parquet_and_integrates_with_preparation(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        hi_parquet = self.root / "hin_Deva-000.parquet"
        mr_parquet = self.root / "mar_Deva-000.parquet"
        pq.write_table(
            pa.table({
                "text": [
                    "हिंदी भाषा देवनागरी लिपि में लिखी जाती है और यह भारत की प्रमुख भाषाओं में से एक है। इसके साहित्य, विज्ञान और संस्कृति का इतिहास अत्यंत प्राचीन तथा समृद्ध है।",
                    None,
                    "भारत में अनेक भाषाएँ, बोलियाँ और समृद्ध सांस्कृतिक परंपराएँ हैं जो इस देश की भौगोलिक विविधता, ऐतिहासिक विरासत और सामाजिक एकता को स्पष्ट रूप से दर्शाती हैं।",
                ],
                "id": ["hi-1", "hi-null", "hi-2"],
            }),
            hi_parquet,
        )
        pq.write_table(
            pa.table({
                "text": [
                    "मराठी भाषा ही इंडो-आर्यन भाषाकुळातील एक अत्यंत प्राचीन आणि समृद्ध भाषा असून ती प्रामुख्याने महाराष्ट्र राज्यात व गोव्याच्या काही भागांत बोलली जाते.",
                ],
                "id": ["mr-1"],
            }),
            mr_parquet,
        )

        hi_records = list(
            iter_indiccorp_v2(
                hi_parquet,
                INDIC_METADATA,
                IndicCorpV2SchemaConfig(
                    source_format="parquet",
                    language="hin_Deva",
                    id_field="id",
                    batch_size=1,
                ),
            )
        )
        mr_records = list(
            iter_indiccorp_v2(
                mr_parquet,
                INDIC_METADATA,
                IndicCorpV2SchemaConfig(
                    source_format="parquet",
                    language="mar_Deva",
                    id_field="id",
                    batch_size=1,
                ),
            )
        )
        self.assertEqual(len(hi_records), 2)
        self.assertEqual(len(mr_records), 1)

        canonical = self.root / "indiccorp.canonical.jsonl"
        write_canonical_jsonl(hi_records + mr_records, canonical)

        prepared = self.root / "prepared"
        stats = prepare_normalized_jsonl(
            canonical,
            prepared,
            "indiccorp-v2",
            "pretraining",
            source_version=INDIC_METADATA["version"],
        )
        self.assertEqual(stats["accepted_unique"], 3)
        self.assertEqual(stats["script_counts"], {"Devanagari": 3})
        # Even though both Hindi and Marathi share Devanagari script, language identities remain distinct.
        self.assertEqual(stats["language_counts"], {"hi": 2, "mr": 1})

    def test_indiccorp_v2_cli_requires_registry_approval_and_explicit_options(self):
        urdu_file = self.root / "ur.txt"
        urdu_file.write_text("اردو زبان کی تاریخ برصغیر میں بہت قدیم اور دلچسپ ہے۔\n", encoding="utf-8")
        manifest_path = self.root / "manifest.json"
        output_path = self.root / "ur.canonical.jsonl"

        with patch(
            "sys.argv",
            [
                "read_dataset.py",
                "--dataset-id",
                "indiccorp-v2",
                "--indiccorp-format",
                "txt_lines",
                "--language",
                "urd_Arab",
                "--input",
                str(urdu_file),
                "--manifest",
                str(manifest_path),
                "--output",
                str(output_path),
            ],
        ):
            with self.assertRaises(PermissionError):
                read_dataset_main()
        self.assertFalse(output_path.exists())

        file_bytes = urdu_file.read_bytes()
        manifest_obj = {
            "schema_version": 1,
            "dataset_id": "indiccorp-v2",
            "source_version": INDIC_METADATA["version"],
            "source_file_selection": "ur.txt",
            "files": [
                {
                    "path": "ur.txt",
                    "size_bytes": len(file_bytes),
                    "sha256": hashlib.sha256(file_bytes).hexdigest(),
                }
            ],
        }
        manifest_path.write_text(json.dumps(manifest_obj) + "\n", encoding="utf-8")
        approved_item = {
            "id": "indiccorp-v2",
            "status": "candidate",
            "license_review_status": "cleared",
            "license_review_note": "Synthetic test only",
            "license_evidence_url": "https://example.invalid/license",
            "acquisition_status": "acquired",
            "download_status": "acquired",
            "ingestion_status": "authorized",
            "source_version_pin": INDIC_METADATA["version"],
            "source_file_selection": "ur.txt",
            "source_url": INDIC_METADATA["source_url"],
            "terms_url": INDIC_METADATA["terms_url"],
            "license_id": INDIC_METADATA["license_id"],
            "files_manifest_uri": str(manifest_path),
            "files_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        }

        with patch("scripts.read_dataset.require_ingestion_authorized", return_value=approved_item):
            with patch(
                "sys.argv",
                [
                    "read_dataset.py",
                    "--dataset-id",
                    "indiccorp-v2",
                    "--indiccorp-format",
                    "txt_lines",
                    "--language",
                    "urd_Arab",
                    "--input",
                    str(urdu_file),
                    "--manifest",
                    str(manifest_path),
                    "--output",
                    str(output_path),
                ],
            ):
                read_dataset_main()

        rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source"]["language"], "ur")
        self.assertEqual(rows[0]["source"]["source_split"], "urd_Arab")


if __name__ == "__main__":
    unittest.main()
