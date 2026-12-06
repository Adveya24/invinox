import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from data.tokenized_shards import (
    ShardBuilderConfig,
    build_tokenized_shards,
    select_token_dtype,
    verify_tokenized_manifest,
)
from scripts.build_tokenized_shards import main as build_shards_main
from tokenizer.build import save_tokenizer_artifact, train_bpe


class TokenizedShardsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_dtype_selection_and_packed_shard_manifest_integrity(self):
        self.assertEqual(select_token_dtype(50000), "uint16")
        self.assertEqual(select_token_dtype(65535), "uint16")
        self.assertEqual(select_token_dtype(65536), "uint32")

        texts = [
            "Photosynthesis converts light energy into chemical energy in plants and algae. " * 4,
            "भारत में विज्ञान और प्रौद्योगिकी का इतिहास अत्यंत समृद्ध है और यह विकास का आधार है। " * 3,
            "def attention(q, k, v): return q @ k.transpose(-2, -1) " * 4,
        ]
        tok = train_bpe(texts * 10, vocab_size=512, min_frequency=2)
        tok_meta = save_tokenizer_artifact(tok, self.root / "tok", target_vocab_size=512)

        train_p = self.root / "train.jsonl"
        val_p = self.root / "validation.jsonl"
        test_p = self.root / "test.jsonl"
        train_p.write_text(
            "\n".join(
                json.dumps({"text": t, "source": {"dataset_id": "fineweb-edu", "language": "en"}}, ensure_ascii=False)
                for t in texts * 3
            ) + "\n",
            encoding="utf-8",
        )
        val_p.write_text(
            json.dumps({"text": texts[0], "source": {"dataset_id": "fineweb-edu", "language": "en"}}) + "\n",
            encoding="utf-8",
        )
        test_p.write_text(
            json.dumps({"text": texts[1], "source": {"dataset_id": "indiccorp-v2", "language": "hi"}}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        shards_dir = self.root / "shards"
        cfg = ShardBuilderConfig(sequence_length=32, max_tokens_per_shard=200, cross_document_packing=True)
        manifest = build_tokenized_shards(
            {"train": train_p, "validation": val_p, "test": test_p},
            shards_dir,
            tok,
            tokenizer_version=tok_meta["version"],
            tokenizer_sha256=tok_meta["tokenizer_sha256"],
            source_manifest_hashes={"fineweb-edu": "a" * 64},
            config=cfg,
        )

        self.assertEqual(manifest["dtype"], "uint16")
        self.assertEqual(manifest["sequence_length"], 32)
        self.assertEqual(manifest["chunk_length"], 33)
        self.assertGreater(manifest["total_sequences"], 0)

        verified = verify_tokenized_manifest(
            shards_dir / "tokenized_manifest.json",
            expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
            expected_sequence_length=32,
            expected_vocab_size=512,
        )
        first_shard = shards_dir / verified["shards"][0]["path"]
        arr = np.memmap(first_shard, dtype=np.uint16, mode="r")
        self.assertEqual(arr.size % 33, 0)

        # Immutable manifest refuses silent overwrite.
        with self.assertRaises(FileExistsError):
            build_tokenized_shards(
                {"train": train_p},
                shards_dir,
                tok,
                tokenizer_version=tok_meta["version"],
                tokenizer_sha256=tok_meta["tokenizer_sha256"],
                source_manifest_hashes={"fineweb-edu": "a" * 64},
                config=cfg,
            )

        # Tampering a shard fails verification.
        with first_shard.open("r+b") as fh:
            fh.seek(0)
            fh.write(b"\xff\xff")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify_tokenized_manifest(shards_dir / "tokenized_manifest.json")

    def test_cli_blocks_unapproved_dataset(self):
        with patch(
            "sys.argv",
            [
                "build_tokenized_shards.py",
                "--dataset-ids",
                "fineweb-edu",
                "--train",
                str(self.root / "t.jsonl"),
                "--validation",
                str(self.root / "v.jsonl"),
                "--test",
                str(self.root / "te.jsonl"),
                "--tokenizer-dir",
                str(self.root / "tok"),
                "--output-dir",
                str(self.root / "out"),
            ],
        ):
            with self.assertRaises(PermissionError):
                build_shards_main()

    def test_large_corpus_bounded_shuffle_cross_shard_language_and_resume(self):
        texts = [
            f"English scientific document {i} discussing thermodynamics, calculus, and optimization methods in detail."
            for i in range(1500)
        ] + [
            f"भारत में विज्ञान और प्रौद्योगिकी का इतिहास अत्यंत समृद्ध है दस्तावेज़ संख्या {i}।"
            for i in range(1000)
        ]
        tok = train_bpe(texts[:200] * 3, vocab_size=640, min_frequency=2)
        tok_meta = save_tokenizer_artifact(tok, self.root / "tok_large", target_vocab_size=640)

        train_p = self.root / "large_train.jsonl"
        val_p = self.root / "large_val.jsonl"
        with train_p.open("w", encoding="utf-8") as fh:
            # One extra-long Hindi document spanning multiple chunks and shards
            long_hi = ("भारत में खगोल विज्ञान, गणित, चिकित्सा और साहित्य की दीर्घ परंपरा रही है। " * 25).strip()
            fh.write(json.dumps({"text": long_hi, "source": {"dataset_id": "indiccorp-v2", "language": "hi"}}, ensure_ascii=False) + "\n")
            for idx, txt in enumerate(texts):
                lang = "en" if idx < 1500 else "hi"
                ds = "fineweb-edu" if lang == "en" else "indiccorp-v2"
                fh.write(json.dumps({"text": txt, "source": {"dataset_id": ds, "language": lang}}, ensure_ascii=False) + "\n")
        val_p.write_text(
            json.dumps({"text": texts[0], "source": {"dataset_id": "fineweb-edu", "language": "en"}}) + "\n",
            encoding="utf-8",
        )

        cfg = ShardBuilderConfig(
            sequence_length=32,
            max_tokens_per_shard=2000,
            cross_document_packing=True,
            pad_final_remainder=True,
            shuffle_seed=77,
            shuffle_buckets=8,
            shuffle_buffer_docs=64,
        )
        dir_a = self.root / "shards_a"
        dir_b = self.root / "shards_b"
        m_a = build_tokenized_shards(
            {"train": train_p, "validation": val_p},
            dir_a,
            tok,
            tokenizer_version=tok_meta["version"],
            tokenizer_sha256=tok_meta["tokenizer_sha256"],
            source_manifest_hashes={"fineweb-edu": "a" * 64, "indiccorp-v2": "b" * 64},
            config=cfg,
        )
        m_b = build_tokenized_shards(
            {"train": train_p, "validation": val_p},
            dir_b,
            tok,
            tokenizer_version=tok_meta["version"],
            tokenizer_sha256=tok_meta["tokenizer_sha256"],
            source_manifest_hashes={"fineweb-edu": "a" * 64, "indiccorp-v2": "b" * 64},
            config=cfg,
        )

        # Deterministic rerun + zero document loss + multiple shards
        self.assertEqual(m_a["splits"]["train"]["documents"], 2501)
        self.assertGreater(len(m_a["shards"]), 5)
        self.assertEqual([s["sha256"] for s in m_a["shards"]], [s["sha256"] for s in m_b["shards"]])

        # Exact per-shard token/language accounting invariant on EVERY shard!
        for shard in m_a["shards"]:
            lang_sum = sum(shard["language_counts"].values())
            self.assertEqual(lang_sum + shard["padded_tokens"], shard["num_tokens"])
        total_lang = sum(m_a["language_distribution"].values())
        total_pad = sum(m_a["padded_tokens_by_split"].values())
        self.assertEqual(total_lang + total_pad, m_a["total_tokens"])

        # Sub-split interruption + resume yields byte-identical shards!
        dir_res = self.root / "shards_resume"
        def _interrupt_after_bucket_2(_split: str, unit_idx: int) -> None:
            if unit_idx == 2:
                raise RuntimeError("Simulated mid-split interruption")

        with self.assertRaisesRegex(RuntimeError, "Simulated mid-split interruption"):
            build_tokenized_shards(
                {"train": train_p, "validation": val_p},
                dir_res,
                tok,
                tokenizer_version=tok_meta["version"],
                tokenizer_sha256=tok_meta["tokenizer_sha256"],
                source_manifest_hashes={"fineweb-edu": "a" * 64, "indiccorp-v2": "b" * 64},
                config=cfg,
                resume=True,
                _bucket_hook=_interrupt_after_bucket_2,
            )
        m_res = build_tokenized_shards(
            {"train": train_p, "validation": val_p},
            dir_res,
            tok,
            tokenizer_version=tok_meta["version"],
            tokenizer_sha256=tok_meta["tokenizer_sha256"],
            source_manifest_hashes={"fineweb-edu": "a" * 64, "indiccorp-v2": "b" * 64},
            config=cfg,
            resume=True,
        )
        self.assertEqual([s["sha256"] for s in m_res["shards"]], [s["sha256"] for s in m_a["shards"]])
        self.assertEqual(m_res["language_distribution"], m_a["language_distribution"])


if __name__ == "__main__":
    unittest.main()
