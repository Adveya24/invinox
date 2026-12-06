import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from data.tokenized_shards import ShardBuilderConfig, build_tokenized_shards
from scripts.train_invinox import PRETRAIN_CONFIRM_PHRASE, main as train_cli_main, run_preflight_checks
from tokenizer.build import save_tokenizer_artifact, train_bpe
from training.config import TrainingConfig
from training.dataloader import ResumableDistributedSampler, build_dataloader
from training.storage import verify_and_load_checkpoint
from training.trainer import run_pretraining_loop


def _ddp_worker(rank: int, world_size: int, port: int, cfg_dict: dict, model_cfg: dict, tok_sha: str, ckpt_dir_str: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        cfg = TrainingConfig(**{**cfg_dict, "checkpoint_dir": ckpt_dir_str, "max_steps": 2})
        sum1 = run_pretraining_loop(
            cfg,
            model_cfg,
            expected_tokenizer_sha256=tok_sha,
            rank=rank,
            world_size=world_size,
            device=torch.device("cpu"),
            stop_after_steps=1,
            synthetic_test_mode=True,
        )
        dist.barrier()
        ckpt_step1 = str(Path(ckpt_dir_str) / "step_00000001")
        sum2 = run_pretraining_loop(
            cfg,
            model_cfg,
            expected_tokenizer_sha256=tok_sha,
            resume_from=ckpt_step1,
            rank=rank,
            world_size=world_size,
            device=torch.device("cpu"),
            synthetic_test_mode=True,
        )
        assert sum1["steps_completed"] == 1
        assert sum2["steps_completed"] == 2
        assert sum2["tokens_seen"] > sum1["tokens_seen"]
    finally:
        dist.destroy_process_group()


def _cuda_fsdp_worker(
    rank: int,
    world_size: int,
    port: int,
    cfg_dict: dict,
    model_cfg: dict,
    tok_sha: str,
    full_ckpt_dir_str: str,
    res_ckpt_dir_str: str,
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    device_idx = rank % torch.cuda.device_count()
    torch.cuda.set_device(device_idx)
    device = torch.device("cuda", device_idx)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        assert dist.get_backend() == "nccl"
        cfg_full = TrainingConfig(**{**cfg_dict, "checkpoint_dir": full_ckpt_dir_str, "max_steps": 2})
        sum_full = run_pretraining_loop(
            cfg_full,
            model_cfg,
            expected_tokenizer_sha256=tok_sha,
            rank=rank,
            world_size=world_size,
            device=device,
            synthetic_test_mode=True,
        )
        dist.barrier()

        cfg_res = TrainingConfig(**{**cfg_dict, "checkpoint_dir": res_ckpt_dir_str, "max_steps": 2})
        sum1 = run_pretraining_loop(
            cfg_res,
            model_cfg,
            expected_tokenizer_sha256=tok_sha,
            rank=rank,
            world_size=world_size,
            device=device,
            stop_after_steps=1,
            synthetic_test_mode=True,
        )
        dist.barrier()
        ckpt_step1 = str(Path(res_ckpt_dir_str) / "step_00000001")
        sum2 = run_pretraining_loop(
            cfg_res,
            model_cfg,
            expected_tokenizer_sha256=tok_sha,
            resume_from=ckpt_step1,
            rank=rank,
            world_size=world_size,
            device=device,
            synthetic_test_mode=True,
        )
        dist.barrier()
        assert sum1["steps_completed"] == 1
        assert sum2["steps_completed"] == 2
        assert sum2["tokens_seen"] == sum_full["tokens_seen"]
        # Verify step 2 loss & grad norm match uninterrupted CUDA FSDP run.
        strip_tps = lambda rows: [{k: v for k, v in r.items() if k != "tokens_per_sec"} for r in rows]
        assert strip_tps(sum2["history"]) == strip_tps(sum_full["history"][1:])
    finally:
        dist.destroy_process_group()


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

        # Uninterrupted 4-step baseline on CPU for exact deterministic comparison against resumed run.
        ckpt_full = self.root / "ckpts_full"
        cfg_full = TrainingConfig(**{
            **cfg_part1.__dict__,
            "mixed_precision": "fp32",
            "max_steps": 4,
            "checkpoint_interval": 2,
            "checkpoint_dir": str(ckpt_full),
        })
        sum_full = run_pretraining_loop(
            cfg_full,
            model_cfg,
            expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
            device=torch.device("cpu"),
            synthetic_test_mode=True,
        )

        # Two-part resumed run (2 steps -> resume -> 4 steps) with identical max_steps=4 schedule!
        ckpt_resumed = self.root / "ckpts_resumed"
        cfg_r = TrainingConfig(**{
            **cfg_part1.__dict__,
            "mixed_precision": "fp32",
            "max_steps": 4,
            "checkpoint_interval": 2,
            "checkpoint_dir": str(ckpt_resumed),
        })
        sum1 = run_pretraining_loop(
            cfg_r,
            model_cfg,
            expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
            device=torch.device("cpu"),
            stop_after_steps=2,
            synthetic_test_mode=True,
        )
        self.assertEqual(sum1["steps_completed"], 2)
        self.assertIsNotNone(sum1["last_checkpoint"])

        sum2 = run_pretraining_loop(
            cfg_r,
            model_cfg,
            expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
            resume_from=sum1["last_checkpoint"],
            device=torch.device("cpu"),
            synthetic_test_mode=True,
        )
        self.assertEqual(sum2["steps_completed"], 4)
        self.assertEqual(sum2["tokens_seen"], sum_full["tokens_seen"])
        # Losses at steps 3 and 4 MUST match the uninterrupted run (proving no replayed samples + RNG parity).
        strip_tps = lambda rows: [{k: v for k, v in r.items() if k != "tokens_per_sec"} for r in rows]
        self.assertEqual(strip_tps(sum2["history"]), strip_tps(sum_full["history"][2:]))

        full_ckpt = verify_and_load_checkpoint(ckpt_full / "step_00000004", restore_rng=False)
        resumed_ckpt = verify_and_load_checkpoint(ckpt_resumed / "step_00000004", restore_rng=False)
        for k in full_ckpt["model"]:
            self.assertTrue(
                torch.allclose(full_ckpt["model"][k], resumed_ckpt["model"][k], atol=1e-6),
                f"Weight mismatch on {k} after checkpoint resume",
            )

    def test_sampler_epoch_rollover_and_distributed_rank_resume(self):
        tok_dir, tok_meta, manifest_path, model_cfg = self._make_synthetic_setup()

        # Distributed rank 0 and rank 1 save and restore at their exact disjoint positions.
        for rank in (0, 1):
            loader_a, sampler_a, ds = build_dataloader(
                manifest_path,
                "train",
                model_config=model_cfg,
                batch_size=2,
                expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
                seed=99,
                rank=rank,
                world_size=2,
            )
            it_a = iter(loader_a)
            b0 = next(it_a)
            sampler_a.sample_offset = 2  # 1 batch of 2 samples consumed
            saved_state = sampler_a.state_dict()
            b1_expected = next(it_a)

            loader_b, sampler_b, _ = build_dataloader(
                manifest_path,
                "train",
                model_config=model_cfg,
                batch_size=2,
                expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
                seed=99,
                rank=rank,
                world_size=2,
            )
            sampler_b.load_state_dict(saved_state)
            b1_actual = next(iter(loader_b))
            self.assertTrue(torch.equal(b1_actual["input_ids"], b1_expected["input_ids"]))
            self.assertFalse(torch.equal(b1_actual["input_ids"], b0["input_ids"]))

            # Epoch transition resets sample_offset cleanly to 0.
            sampler_b.set_epoch(1)
            self.assertEqual(sampler_b.epoch, 1)
            self.assertEqual(sampler_b.sample_offset, 0)
            self.assertGreater(len(ds), 0)

        # World size mismatch on sampler restore fails closed.
        s_bad = ResumableDistributedSampler(10, seed=99, rank=0, world_size=4)
        with self.assertRaisesRegex(ValueError, "world_size mismatch"):
            s_bad.load_state_dict({"epoch": 0, "sample_offset": 2, "world_size": 2, "seed": 99})

    def test_trainer_safety_topology_precision_resume_and_fsdp_multirank(self):
        tok_dir, tok_meta, manifest_path, model_cfg = self._make_synthetic_setup()

        # 1. Production mode rejects unapproved dataset in manifest.
        approved_cfg = TrainingConfig(
            config_name="prod-gate-test",
            model_config_path="configs/invinox_tiny.json",
            tokenizer_dir=str(tok_dir),
            tokenizer_sha256=tok_meta["tokenizer_sha256"],
            tokenized_manifest_path=str(manifest_path),
            sequence_length=32,
            micro_batch_size=2,
            gradient_accumulation_steps=1,
            world_size_target=8,
            optimizer="adamw",
            learning_rate=1e-3,
            min_learning_rate=1e-4,
            weight_decay=0.01,
            beta1=0.9,
            beta2=0.95,
            grad_clip=1.0,
            warmup_steps=1,
            scheduler="cosine",
            mixed_precision="bf16",
            distributed_mode="none",
            activation_checkpointing=False,
            checkpoint_interval=1,
            eval_interval=1,
            log_interval=1,
            seed=42,
            target_token_budget=100,
            max_steps=1,
            checkpoint_dir=str(self.root / "prod_ckpts"),
            cloud_bucket="gs://invinox-research-adveya24-2026",
            cloud_region="ASIA-SOUTH1",
            cloud_service_account="invinox-trainer@invinox.iam.gserviceaccount.com",
            enabled=True,
            approval_status="approved",
        )
        # Topology mismatch (world_size=1 vs world_size_target=8) fails closed!
        with self.assertRaisesRegex(RuntimeError, "world_size_target=8"):
            run_pretraining_loop(
                approved_cfg,
                model_cfg,
                expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
                world_size=1,
                synthetic_test_mode=False,
            )

        # Unapproved dataset in manifest fails closed even when world_size matches!
        cfg_1gpu = TrainingConfig(**{**approved_cfg.__dict__, "world_size_target": 1})
        with self.assertRaises(PermissionError):
            run_pretraining_loop(
                cfg_1gpu,
                model_cfg,
                expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
                world_size=1,
                synthetic_test_mode=False,
            )

        # Native BF16 requested on CPU fails closed when approved registry mocked.
        with patch("training.trainer.require_approved_dataset", return_value={"id": "fineweb-edu"}):
            with self.assertRaisesRegex(RuntimeError, "no CUDA device"):
                run_pretraining_loop(
                    cfg_1gpu,
                    model_cfg,
                    expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
                    device=torch.device("cpu"),
                    world_size=1,
                    synthetic_test_mode=False,
                )

        # 2. Resume checkpoint config mismatches fail closed.
        base_cfg = TrainingConfig(**{
            **cfg_1gpu.__dict__,
            "mixed_precision": "fp32",
            "checkpoint_dir": str(self.root / "mismatch_ckpts"),
            "enabled": False,
        })
        s = run_pretraining_loop(
            base_cfg,
            model_cfg,
            expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
            device=torch.device("cpu"),
            synthetic_test_mode=True,
        )
        # Tokenizer SHA mismatch
        with self.assertRaisesRegex(ValueError, "tokenizer_sha256 mismatch|Tokenized manifest tokenizer_sha256 mismatch"):
            run_pretraining_loop(
                TrainingConfig(**{**base_cfg.__dict__, "max_steps": 2}),
                model_cfg,
                expected_tokenizer_sha256="f" * 64,
                resume_from=s["last_checkpoint"],
                device=torch.device("cpu"),
                synthetic_test_mode=True,
            )
        # Model config hash mismatch (changed hidden_size)
        bad_model_cfg = {**model_cfg, "hidden_size": 128, "head_dim": 32}
        with self.assertRaisesRegex(ValueError, "model_config_hash mismatch"):
            run_pretraining_loop(
                TrainingConfig(**{**base_cfg.__dict__, "max_steps": 2}),
                bad_model_cfg,
                expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
                resume_from=s["last_checkpoint"],
                device=torch.device("cpu"),
                synthetic_test_mode=True,
            )

        # 3. Real 2-rank DDP save + load round-trip on CPU gloo.
        import socket
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        free_port = sock.getsockname()[1]
        sock.close()

        ddp_cfg = TrainingConfig(**{
            **base_cfg.__dict__,
            "distributed_mode": "ddp",
            "world_size_target": 2,
            "activation_checkpointing": False,
        })
        mp.spawn(
            _ddp_worker,
            args=(2, free_port, ddp_cfg.__dict__, model_cfg, tok_meta["tokenizer_sha256"], str(self.root / "ddp_ckpts")),
            nprocs=2,
            join=True,
        )
        self.assertTrue((self.root / "ddp_ckpts" / "step_00000002" / "checkpoint_manifest.json").is_file())

    def test_cuda_fsdp_checkpoint_save_and_restore(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable: CUDA FSDP checkpoint validation NOT RUN")

        import socket
        tok_dir, tok_meta, manifest_path, model_cfg = self._make_synthetic_setup()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        free_port = sock.getsockname()[1]
        sock.close()

        fsdp_world = min(2, torch.cuda.device_count())
        fsdp_cfg = TrainingConfig(
            config_name="cuda-fsdp-test",
            model_config_path="configs/invinox_tiny.json",
            tokenizer_dir=str(tok_dir),
            tokenizer_sha256=tok_meta["tokenizer_sha256"],
            tokenized_manifest_path=str(manifest_path),
            sequence_length=32,
            micro_batch_size=2,
            gradient_accumulation_steps=1,
            world_size_target=fsdp_world,
            optimizer="adamw",
            learning_rate=1e-3,
            min_learning_rate=1e-4,
            weight_decay=0.01,
            beta1=0.9,
            beta2=0.95,
            grad_clip=1.0,
            warmup_steps=1,
            scheduler="cosine",
            mixed_precision="fp32",
            distributed_mode="fsdp",
            activation_checkpointing=False,
            checkpoint_interval=1,
            eval_interval=2,
            log_interval=1,
            seed=42,
            target_token_budget=500,
            max_steps=2,
            checkpoint_dir=str(self.root / "fsdp_unused"),
            cloud_bucket="gs://invinox-research-adveya24-2026",
            cloud_region="ASIA-SOUTH1",
            cloud_service_account="invinox-trainer@invinox.iam.gserviceaccount.com",
            enabled=False,
        )
        full_dir = self.root / "fsdp_full"
        res_dir = self.root / "fsdp_res"
        mp.spawn(
            _cuda_fsdp_worker,
            args=(fsdp_world, free_port, fsdp_cfg.__dict__, model_cfg, tok_meta["tokenizer_sha256"], str(full_dir), str(res_dir)),
            nprocs=fsdp_world,
            join=True,
        )

        # Verify restored model weights AND optimizer state match uninterrupted CUDA FSDP run.
        full_ckpt = verify_and_load_checkpoint(full_dir / "step_00000002", restore_rng=False)
        res_ckpt = verify_and_load_checkpoint(res_dir / "step_00000002", restore_rng=False)
        self.assertEqual(set(full_ckpt["model"].keys()), set(res_ckpt["model"].keys()))
        for key in full_ckpt["model"]:
            self.assertTrue(
                torch.allclose(full_ckpt["model"][key], res_ckpt["model"][key], atol=1e-6),
                f"CUDA FSDP model weight mismatch on {key}",
            )
        opt_full_state = full_ckpt["optimizer"]["state"]
        opt_res_state = res_ckpt["optimizer"]["state"]
        self.assertGreater(len(opt_res_state), 0)
        self.assertEqual(set(opt_full_state.keys()), set(opt_res_state.keys()))
        for param_id in opt_full_state:
            self.assertEqual(opt_full_state[param_id]["step"], opt_res_state[param_id]["step"])
            self.assertTrue(
                torch.allclose(opt_full_state[param_id]["exp_avg"], opt_res_state[param_id]["exp_avg"], atol=1e-6)
            )
            self.assertTrue(
                torch.allclose(opt_full_state[param_id]["exp_avg_sq"], opt_res_state[param_id]["exp_avg_sq"], atol=1e-6)
            )

    def test_genuine_dry_run_preflight_checks(self):
        repo_root = Path(__file__).resolve().parents[1]
        pilot_cfg = repo_root / "configs" / "training" / "invinox_3b_pilot.json"

        # 1. Current repo dry-run MUST report BLOCKED with explicit blockers and never train.
        blocked_report = run_preflight_checks(pilot_cfg, repo_root=repo_root)
        self.assertEqual(blocked_report["status"], "BLOCKED")
        self.assertFalse(blocked_report["training_executed"])
        self.assertGreater(len(blocked_report["blockers"]), 0)

        # 2. Valid synthetic setup -> READY.
        tok_dir, tok_meta, manifest_path, model_cfg = self._make_synthetic_setup()
        model_cfg_path = self.root / "tiny_model.json"
        model_cfg_path.write_text(json.dumps(model_cfg), encoding="utf-8")

        reg_path = self.root / "registry.json"
        reg_path.write_text(
            json.dumps({
                "schema_version": 1,
                "datasets": [{
                    "id": "fineweb-edu",
                    "name": "FineWeb-Edu",
                    "status": "candidate",
                    "license_review_status": "cleared",
                    "license_review_note": "Synthetic test clearance",
                    "license_evidence_url": "https://example.invalid/license",
                    "acquisition_status": "acquired",
                    "download_status": "acquired",
                    "source_version_pin": "synthetic-v1",
                    "source_file_selection": "fw.parquet",
                    "files_manifest_uri": "gs://example/fw.json",
                    "files_manifest_sha256": "a" * 64,
                    "ingestion_status": "ingested",
                    "ingestion_manifest_sha256": "b" * 64,
                    "processing_audit_note": "Synthetic audit",
                    "training_status": "approved",
                    "training_approval_note": "Synthetic approval",
                }],
            }),
            encoding="utf-8",
        )

        valid_cfg = json.loads(pilot_cfg.read_text(encoding="utf-8"))
        valid_cfg.update({
            "enabled": True,
            "approval_status": "approved",
            "model_config_path": str(model_cfg_path),
            "tokenizer_dir": str(tok_dir),
            "tokenizer_sha256": tok_meta["tokenizer_sha256"],
            "tokenized_manifest_path": str(manifest_path),
            "sequence_length": 32,
            "world_size_target": 1,
            "distributed_mode": "none",
            "mixed_precision": "fp32",
        })
        valid_cfg_path = self.root / "valid_train_cfg.json"
        valid_cfg_path.write_text(json.dumps(valid_cfg), encoding="utf-8")

        ready = run_preflight_checks(
            valid_cfg_path,
            repo_root=repo_root,
            registry_path=reg_path,
            detected_world_size=1,
            cuda_available=False,
            bf16_supported=False,
        )
        self.assertEqual(ready["status"], "READY", ready["blockers"])
        self.assertFalse(ready["training_executed"])
        self.assertEqual(ready["blockers"], [])

        # 3. Missing tokenizer -> BLOCKED
        missing_tok_cfg = dict(valid_cfg, tokenizer_dir=str(self.root / "missing_tok"))
        missing_tok_path = self.root / "missing_tok_cfg.json"
        missing_tok_path.write_text(json.dumps(missing_tok_cfg), encoding="utf-8")
        r_missing_tok = run_preflight_checks(
            missing_tok_path, repo_root=repo_root, registry_path=reg_path, detected_world_size=1
        )
        self.assertEqual(r_missing_tok["status"], "BLOCKED")
        self.assertTrue(any("Tokenizer check failed" in b for b in r_missing_tok["blockers"]))

        # 4. Mismatched tokenizer hash -> BLOCKED
        bad_hash_cfg = dict(valid_cfg, tokenizer_sha256="0" * 64)
        bad_hash_path = self.root / "bad_hash_cfg.json"
        bad_hash_path.write_text(json.dumps(bad_hash_cfg), encoding="utf-8")
        r_bad_hash = run_preflight_checks(
            bad_hash_path, repo_root=repo_root, registry_path=reg_path, detected_world_size=1
        )
        self.assertEqual(r_bad_hash["status"], "BLOCKED")
        self.assertTrue(any("Tokenizer check failed" in b for b in r_bad_hash["blockers"]))

        # 5. Unapproved source dataset -> BLOCKED
        r_unapproved = run_preflight_checks(
            valid_cfg_path,
            repo_root=repo_root,
            registry_path=repo_root / "configs" / "dataset_registry.json",
            detected_world_size=1,
        )
        self.assertEqual(r_unapproved["status"], "BLOCKED")
        self.assertTrue(any("Registry approval check failed" in b for b in r_unapproved["blockers"]))

        # 6. Corrupted shard -> BLOCKED
        shard_file = manifest_path.parent / json.loads(manifest_path.read_text())["shards"][0]["path"]
        with shard_file.open("r+b") as fh:
            fh.seek(0)
            fh.write(b"\xff\xff")
        r_corrupt = run_preflight_checks(
            valid_cfg_path, repo_root=repo_root, registry_path=reg_path, detected_world_size=1
        )
        self.assertEqual(r_corrupt["status"], "BLOCKED")
        self.assertTrue(any("Tokenized manifest check failed" in b for b in r_corrupt["blockers"]))

    def test_train_cli_blocks_disabled_proposal_configs_and_supports_dry_run(self):
        repo_root = Path(__file__).resolve().parents[1]
        pilot_cfg = repo_root / "configs" / "training" / "invinox_3b_pilot.json"

        with patch("sys.argv", ["train_invinox.py", "--config", str(pilot_cfg)]):
            with self.assertRaises(PermissionError):
                train_cli_main()

        with patch("sys.argv", ["train_invinox.py", "--config", str(pilot_cfg), "--dry-run"]):
            train_cli_main()

        # Even if an enabled config is mocked, missing GCS confirmation fails closed.
        enabled_cfg = self.root / "enabled.json"
        raw = json.loads(pilot_cfg.read_text(encoding="utf-8"))
        raw["enabled"] = True
        raw["approval_status"] = "approved"
        raw["tokenizer_sha256"] = "a" * 64
        raw["world_size_target"] = 1
        raw["model_config_path"] = str(repo_root / "configs" / "invinox_3b.json")
        enabled_cfg.write_text(json.dumps(raw), encoding="utf-8")
        with patch("sys.argv", [
            "train_invinox.py",
            "--config", str(enabled_cfg),
            "--confirm-pretraining", PRETRAIN_CONFIRM_PHRASE,
            "--allow-cloud-upload",
            "--confirm-cloud-upload", "WRONG",
        ]):
            with self.assertRaises((FileNotFoundError, PermissionError, ValueError)):
                train_cli_main()


if __name__ == "__main__":
    unittest.main()
