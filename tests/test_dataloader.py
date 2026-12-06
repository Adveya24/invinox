import json
import tempfile
import unittest
from pathlib import Path

import torch

from data.tokenized_shards import ShardBuilderConfig, build_tokenized_shards
from tokenizer.build import save_tokenizer_artifact, train_bpe
from training.dataloader import build_dataloader


class TrainingDataLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _build_fixture(self):
        texts = [
            f"Invinox synthetic training document {i} covering science, math, and Indian history."
            for i in range(40)
        ]
        tok = train_bpe(texts * 4, vocab_size=400, min_frequency=2)
        tok_meta = save_tokenizer_artifact(tok, self.root / "tok", target_vocab_size=400)

        splits = {}
        for name, start, end in (("train", 0, 28), ("validation", 28, 34), ("test", 34, 40)):
            p = self.root / f"{name}.jsonl"
            p.write_text(
                "\n".join(
                    json.dumps({"text": texts[i], "source": {"dataset_id": "fineweb-edu", "language": "en"}})
                    for i in range(start, end)
                ) + "\n",
                encoding="utf-8",
            )
            splits[name] = p

        shards_dir = self.root / "shards"
        manifest = build_tokenized_shards(
            splits,
            shards_dir,
            tok,
            tokenizer_version=tok_meta["version"],
            tokenizer_sha256=tok_meta["tokenizer_sha256"],
            source_manifest_hashes={"fineweb-edu": "a" * 64},
            config=ShardBuilderConfig(sequence_length=32, max_tokens_per_shard=400, cross_document_packing=True),
        )
        model_cfg = {
            "vocab_size": 400,
            "max_sequence_length": 32,
        }
        return shards_dir / "tokenized_manifest.json", tok_meta, model_cfg, manifest

    def test_shapes_dtypes_causal_shift_determinism_ranks_and_resume(self):
        manifest_path, tok_meta, model_cfg, _ = self._build_fixture()

        loader1, sampler1, ds1 = build_dataloader(
            manifest_path,
            "train",
            model_config=model_cfg,
            batch_size=2,
            expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
            seed=123,
            num_workers=0,
        )
        loader2, _, _ = build_dataloader(
            manifest_path,
            "train",
            model_config=model_cfg,
            batch_size=2,
            expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
            seed=123,
            num_workers=0,
        )

        batches1 = list(loader1)
        batches2 = list(loader2)
        self.assertGreaterEqual(len(batches1), 2)
        self.assertTrue(torch.equal(batches1[0]["input_ids"], batches2[0]["input_ids"]))
        self.assertTrue(torch.equal(batches1[0]["labels"], batches2[0]["labels"]))

        b = batches1[0]
        self.assertEqual(b["input_ids"].shape, (2, 32))
        self.assertEqual(b["labels"].shape, (2, 32))
        self.assertEqual(b["attention_mask"].shape, (2, 32))
        self.assertEqual(b["input_ids"].dtype, torch.long)
        self.assertEqual(b["labels"].dtype, torch.long)
        # Verify exact 1-step causal shift: labels[:, :-1] == input_ids[:, 1:] (when unpadded)
        self.assertTrue(torch.equal(b["labels"][:, :-1], b["input_ids"][:, 1:]))

        # Resume mid-epoch
        sampler1.sample_offset = 2  # skip first 2 samples (1 batch)
        resumed = list(loader1)
        self.assertEqual(len(resumed), len(batches1) - 1)
        self.assertTrue(torch.equal(resumed[0]["input_ids"], batches1[1]["input_ids"]))

        # Distributed rank partitioning has zero overlap
        r0_loader, _, _ = build_dataloader(
            manifest_path, "train", model_config=model_cfg, batch_size=1, rank=0, world_size=2, seed=123
        )
        r1_loader, _, _ = build_dataloader(
            manifest_path, "train", model_config=model_cfg, batch_size=1, rank=1, world_size=2, seed=123
        )
        r0_seqs = {tuple(batch["input_ids"][0].tolist()) for batch in r0_loader}
        r1_seqs = {tuple(batch["input_ids"][0].tolist()) for batch in r1_loader}
        self.assertTrue(r0_seqs.isdisjoint(r1_seqs))
        self.assertGreater(len(ds1), 0)

        # Multi-worker DataLoader test
        mw_loader, _, _ = build_dataloader(
            manifest_path, "validation", model_config=model_cfg, batch_size=1, num_workers=2
        )
        val_batches = list(mw_loader)
        self.assertGreater(len(val_batches), 0)


if __name__ == "__main__":
    unittest.main()
