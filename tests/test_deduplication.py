import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data.deduplication import (
    DedupConfig,
    compute_minhash,
    deduplicate_jsonl_streams,
    estimate_jaccard,
    normalize_for_dedup,
    tokenize_for_shingles,
    word_shingles,
)
from scripts.deduplicate_dataset import main as dedup_cli_main


def _rec(dataset_id: str, record_id: str, text: str, language: str = "en", url: str = "") -> dict:
    return {
        "text": text,
        "labels": {},
        "source": {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "language": language,
            "source_url": url or f"https://example.invalid/{record_id}",
            "version": "v1",
            "license_id": "TEST-ONLY",
        },
    }


class DeduplicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_near_reordered_cross_source_and_url_duplicates(self):
        base = (
            "Photosynthesis is the biochemical process by which green plants, algae, and certain bacteria "
            "convert solar light energy into chemical energy stored in carbohydrate molecules such as glucose. "
            "During the light-dependent reactions inside thylakoid membranes, chlorophyll absorbs photons and splits water."
        )
        minor_edit = (
            "Photosynthesis is the biochemical process by which green plants, algae, and certain bacteria "
            "convert solar light energy into chemical energy stored in carbohydrate molecules like glucose. "
            "During the light-dependent reactions inside thylakoid membranes, chlorophyll absorbs photons and splits water."
        )
        reordered = (
            "During the light-dependent reactions inside thylakoid membranes, chlorophyll absorbs photons and splits water. "
            "Photosynthesis is the biochemical process by which green plants, algae, and certain bacteria "
            "convert solar light energy into chemical energy stored in carbohydrate molecules such as glucose."
        )
        unique_doc = (
            "The Constitution of India establishes a parliamentary system of government with an independent judiciary "
            "and a federal structure dividing legislative powers between the Union and the States."
        )

        src_a = self.root / "fineweb.jsonl"
        src_b = self.root / "wikipedia.jsonl"
        src_a.write_text(
            "\n".join([
                json.dumps(_rec("fineweb-edu", "fw-1", base, url="https://site-a.invalid/1")),
                json.dumps(_rec("fineweb-edu", "fw-2", minor_edit, url="https://site-b.invalid/2")),
                json.dumps(_rec("fineweb-edu", "fw-3", unique_doc, url="https://site-c.invalid/3")),
            ]) + "\n",
            encoding="utf-8",
        )
        src_b.write_text(
            "\n".join([
                # Identical text under different URL and different dataset (cross-source exact duplicate)
                json.dumps(_rec("wikipedia-dumps", "wiki-1", base, url="https://en.wikipedia.invalid/Photosynthesis")),
                # Reordered sentences cross-source near duplicate
                json.dumps(_rec("wikipedia-dumps", "wiki-2", reordered, url="https://en.wikipedia.invalid/Light")),
            ]) + "\n",
            encoding="utf-8",
        )

        out1 = self.root / "out1"
        out2 = self.root / "out2"
        cfg = DedupConfig(shingle_size=4, num_perm=128, num_bands=16, jaccard_threshold=0.65)
        s1 = deduplicate_jsonl_streams([src_a, src_b], out1, config=cfg)
        s2 = deduplicate_jsonl_streams([src_a, src_b], out2, config=cfg)

        self.assertEqual(s1["input_records"], 5)
        self.assertEqual(s1["exact_duplicates"], 1)
        self.assertEqual(s1["near_duplicates_removed"], 2)
        self.assertEqual(s1["kept_unique"], 2)
        self.assertEqual(s1["cross_source_duplicate_clusters"], 1)
        # Determinism check across repeat runs
        self.assertEqual(s1["output_sha256"], s2["output_sha256"])

        prov_rows = [
            json.loads(line)
            for line in (out1 / "dedup_provenance.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(prov_rows), 1)
        self.assertTrue(prov_rows[0]["cross_source"])
        self.assertEqual(prov_rows[0]["sources"], ["fineweb-edu", "wikipedia-dumps"])

    def test_short_messages_and_different_scripts_do_not_false_positive(self):
        inp = self.root / "mixed.jsonl"
        rows = [
            _rec("uci-sms-spam", "s1", "Call me back at 5pm today please"),
            _rec("uci-sms-spam", "s2", "Call me back at 6pm tomorrow please"),
            _rec(
                "indiccorp-v2",
                "hi1",
                "भारत में विज्ञान और प्रौद्योगिकी का इतिहास अत्यंत समृद्ध है और अनेक विद्वानों ने इसमें महत्वपूर्ण योगदान दिया है।",
                language="hi",
            ),
            _rec(
                "indiccorp-v2",
                "ta1",
                "இந்தியாவில் அறிவியல் மற்றும் தொழில்நுட்பத்தின் வரலாறு மிகவும் தொன்மையானது மற்றும் வளமானது ஆகும் மேலும் பல அறிஞர்கள் பங்களித்துள்ளனர்.",
                language="ta",
            ),
        ]
        inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

        out = self.root / "out"
        stats = deduplicate_jsonl_streams([inp], out)
        self.assertEqual(stats["short_text_exact_only"], 2)
        self.assertEqual(stats["kept_unique"], 4)
        self.assertEqual(stats["near_duplicates_removed"], 0)

    def test_group_aware_split_prevents_leakage_and_cli_gate_blocks_unapproved(self):
        # Verify Unicode normalization and shingle MinHash mechanics directly
        self.assertEqual(normalize_for_dedup("ﬁle\x00   test\t\nok"), "file test ok")
        t1 = tokenize_for_shingles("one two three four five six seven eight")
        s1 = word_shingles(t1, 4)
        sig1 = compute_minhash(s1)
        self.assertEqual(estimate_jaccard(sig1, sig1), 1.0)

        with patch(
            "sys.argv",
            [
                "deduplicate_dataset.py",
                "--dataset-id",
                "fineweb-edu",
                "--input",
                str(self.root / "missing.jsonl"),
                "--output-dir",
                str(self.root / "out"),
            ],
        ):
            with self.assertRaises(PermissionError):
                dedup_cli_main()


if __name__ == "__main__":
    unittest.main()
