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


if __name__ == "__main__":
    unittest.main()
