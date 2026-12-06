import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from data.tokenized_shards import ShardBuilderConfig, build_tokenized_shards
from scripts.train_invinox import main as train_cli_main
from tokenizer.build import save_tokenizer_artifact, train_bpe
from training.config import TrainingConfig
from training.trainer import run_pretraining_loop


class TrainingSystemTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _make_synthetic_setup(self):
        texts = [
            f"Invinox synthetic engineering sequence {i} with repeatable structure for loss convergence."
            for i in range(40)
        ]
        tok = train_bpe(texts * 5, vocab_size=384, min_frequency=2)
        tok_dir = self.root / "tok"
        tok_meta = save_tokenizer_artifact(tok, tok_dir, target_vocab_size=384)

        train_p = self.root / "train.jsonl"
        val_p = self.root / "validation.jsonl"
        test_p = self.root / "test.jsonl"
        train_p.write_text(
            "\n".join(json.dumps({"text": t, "source": {"dataset_id": "fineweb-edu", "language": "en"}}) for t in texts[:30]) + "\n",
            encoding="utf-8",
        )
        val_p.write_text(
            "\n".join(json.dumps({"text": t, "source": {"dataset_id": "fineweb-edu", "language": "en"}}) for t in texts[30:35]) + "\n",
            encoding="utf-8",
        )
        test_p.write_text(
            "\n".join(json.dumps({"text": t, "source": {"dataset_id": "fineweb-edu", "language": "en"}}) for t in texts[35:]) + "\n",
            encoding="utf-8",
        )

        shards_dir = self.root / "shards"
        build_tokenized_shards(
            {"train": train_p, "validation": val_p, "test": test_p},
            shards_dir,
            tok,
            tokenizer_version=tok_meta["version"],
            tokenizer_sha256=tok_meta["tokenizer_sha256"],
            source_manifest_hashes={"fineweb-edu": "a" * 64},
            config=ShardBuilderConfig(sequence_length=32, max_tokens_per_shard=500, cross_document_packing=True),
        )

        model_cfg = {
            "model_name": "Invinox-Tiny-UnitTest",
            "vocab_size": 384,
            "hidden_size": 64,
            "num_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 128,
            "max_sequence_length": 32,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": False,
            "use_bias": False,
        }
        return tok_dir, tok_meta, shards_dir / "tokenized_manifest.json", model_cfg

    def test_synthetic_loop_with_activation_checkpointing_and_checkpoint_resume(self):
        tok_dir, tok_meta, manifest_path, model_cfg = self._make_synthetic_setup()
        ckpt_dir = self.root / "ckpts"

        cfg_part1 = TrainingConfig(
            config_name="tiny-unit-test",
            model_config_path="configs/invinox_tiny.json",
            tokenizer_dir=str(tok_dir),
            tokenizer_sha256=tok_meta["tokenizer_sha256"],
            tokenized_manifest_path=str(manifest_path),
            sequence_length=32,
            micro_batch_size=2,
            gradient_accumulation_steps=2,
            world_size_target=1,
            optimizer="adamw",
            learning_rate=1e-3,
            min_learning_rate=1e-4,
            weight_decay=0.01,
            beta1=0.9,
            beta2=0.95,
            grad_clip=1.0,
            warmup_steps=1,
            scheduler="cosine",
            mixed_precision="fp16" if torch.cuda.is_available() else "fp32",
            distributed_mode="none",
            activation_checkpointing=True,
            checkpoint_interval=2,
            eval_interval=2,
            log_interval=1,
            seed=42,
            target_token_budget=1000,
            max_steps=2,
            checkpoint_dir=str(ckpt_dir),
            cloud_bucket="gs://invinox-research-adveya24-2026",
            cloud_region="ASIA-SOUTH1",
            cloud_service_account="invinox-trainer@invinox.iam.gserviceaccount.com",
            enabled=False,
        )

        # Disabled config without synthetic_test_mode must fail closed.
        with self.assertRaises(PermissionError):
            run_pretraining_loop(cfg_part1, model_cfg, synthetic_test_mode=False)

        sum1 = run_pretraining_loop(
            cfg_part1,
            model_cfg,
            expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
            synthetic_test_mode=True,
        )
        self.assertEqual(sum1["steps_completed"], 2)
        self.assertIsNotNone(sum1["last_checkpoint"])
        self.assertGreater(sum1["tokens_seen"], 0)

        # Resume to step 4.
        cfg_part2 = TrainingConfig(**{**cfg_part1.__dict__, "max_steps": 4})
        sum2 = run_pretraining_loop(
            cfg_part2,
            model_cfg,
            expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
            resume_from=sum1["last_checkpoint"],
            synthetic_test_mode=True,
        )
        self.assertEqual(sum2["steps_completed"], 4)
        self.assertGreater(sum2["tokens_seen"], sum1["tokens_seen"])

    def test_train_cli_blocks_disabled_proposal_configs_and_supports_dry_run(self):
        repo_root = Path(__file__).resolve().parents[1]
        pilot_cfg = repo_root / "configs" / "training" / "invinox_3b_pilot.json"

        with patch("sys.argv", ["train_invinox.py", "--config", str(pilot_cfg)]):
            with self.assertRaises(PermissionError):
                train_cli_main()

        with patch("sys.argv", ["train_invinox.py", "--config", str(pilot_cfg), "--dry-run"]):
            train_cli_main()


if __name__ == "__main__":
    unittest.main()
