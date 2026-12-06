import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.train_tokenizer import main as train_tokenizer_main
from tokenizer.build import (
    SPECIAL_TOKENS,
    save_tokenizer_artifact,
    train_bpe,
    verify_tokenizer_artifact,
)
from tokenizer.evaluate import evaluate_tokenizer


class TokenizerReadinessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_byte_bpe_multilingual_roundtrip_code_emoji_fertility_and_immutability(self):
        corpus = [
            "Invinox is an independently trained 3.087B language model.",
            "भारत में विज्ञान और प्रौद्योगिकी का इतिहास अत्यंत समृद्ध है।",
            "मराठी ही भारतातील एक समृद्ध आणि प्राचीन भाषा आहे.",
            "বাংলা ভাষা ও সাহিত্য অত্যন্ত সমৃদ্ধ এবং প্রাচীন।",
            "தமிழ் மொழி மிகவும் தொன்மையான பாரம்பரியத்தைக் கொண்டுள்ளது.",
            "తెలుగు భాష ద్రావిడ భాషా కుటుంబానికి చెందినది.",
            "اردو زبان کی تاریخ برصغیر میں بہت قدیم ہے۔",
            "Bhai aaj meeting 5pm par hai, please send report aur paise.",
            "def forward(input_ids): return logits[:, :-1, :].contiguous()",
            "Alert: status OK ✅ 🚀 — currency ₹1,250 & €40!",
        ] * 25

        tok = train_bpe(corpus, vocab_size=768, min_frequency=2)
        self.assertLessEqual(tok.get_vocab_size(), 768)
        for sp in SPECIAL_TOKENS:
            self.assertIsNotNone(tok.token_to_id(sp))

        report = evaluate_tokenizer(tok)
        self.assertTrue(report["all_round_trips_passed"], report["round_trip_failures"])
        self.assertTrue(report["id_bounds_valid"])
        self.assertTrue(report["distinct_special_tokens"])
        self.assertEqual(report["missing_special_tokens"], [])
        self.assertEqual(report["unk_occurrences_on_byte_bpe"], 0)
        self.assertIn("hi", report["fertility_by_category"])
        self.assertIn("code", report["fertility_by_category"])

        out_dir = self.root / "tok_artifact"
        meta = save_tokenizer_artifact(tok, out_dir, target_vocab_size=768, immutable_version="v1-test")
        reloaded, loaded_meta = verify_tokenizer_artifact(
            out_dir,
            expected_sha256=meta["tokenizer_sha256"],
            expected_vocab_size=768,
        )
        self.assertEqual(loaded_meta["version"], "v1-test")
        self.assertEqual(reloaded.encode("Test ✅").ids, tok.encode("Test ✅").ids)

        # Immutable lock blocks accidental overwrite.
        with self.assertRaises(FileExistsError):
            save_tokenizer_artifact(tok, out_dir, target_vocab_size=768, immutable_version="v1-test")

    def test_cli_blocks_unapproved_training_and_supports_synthetic_fixture(self):
        sample = self.root / "synthetic.txt"
        sample.write_text("Synthetic corpus line for tokenizer mechanics validation.\n" * 40, encoding="utf-8")

        with patch("sys.argv", ["train_tokenizer.py", "--output", str(self.root / "bad_out")]):
            with self.assertRaises(PermissionError):
                train_tokenizer_main()

        bad_manifest = self.root / "unapproved_manifest.json"
        bad_manifest.write_text(
            json.dumps({
                "datasets": [{
                    "dataset_id": "fineweb-edu",
                    "ingestion_manifest_sha256": "a" * 64,
                    "corpus_path": str(sample),
                    "corpus_sha256": "b" * 64,
                }]
            }),
            encoding="utf-8",
        )
        with patch(
            "sys.argv",
            [
                "train_tokenizer.py",
                "--approved-manifest",
                str(bad_manifest),
                "--output",
                str(self.root / "bad_out2"),
            ],
        ):
            with self.assertRaises(PermissionError):
                train_tokenizer_main()

        syn_out = self.root / "syn_tok"
        with patch(
            "sys.argv",
            [
                "train_tokenizer.py",
                "--synthetic-fixture",
                "--input",
                str(sample),
                "--vocab-size",
                "400",
                "--output",
                str(syn_out),
            ],
        ):
            train_tokenizer_main()
        self.assertTrue((syn_out / "tokenizer.json").is_file())
        self.assertTrue((syn_out / "tokenizer_eval_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
