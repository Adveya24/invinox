"""Hard-gated pretraining CLI for Invinox."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.registry import require_approved_dataset
from data.tokenized_shards import verify_tokenized_manifest
from tokenizer.build import verify_tokenizer_artifact
from training.config import load_training_config
from training.storage import GCS_CONFIRM_PHRASE, GatedGCSStorageBackend, RetentionPolicy
from training.trainer import run_pretraining_loop


PRETRAIN_CONFIRM_PHRASE = "AUTHORIZE INVINOX PRETRAINING"


def main():
    parser = argparse.ArgumentParser(
        description="Invinox gated distributed pretraining runner."
    )
    parser.add_argument("--config", required=True, help="Path to versioned training config JSON")
    parser.add_argument("--resume-from", help="Optional checkpoint directory to resume from")
    parser.add_argument("--dry-run", action="store_true", help="Validate all configs, manifests, and registry gates without training")
    parser.add_argument("--confirm-pretraining", default="", help=f"Must equal {PRETRAIN_CONFIRM_PHRASE!r} to execute real training")
    parser.add_argument("--allow-cloud-upload", action="store_true")
    parser.add_argument("--confirm-cloud-upload", default="")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    cfg, model_cfg = load_training_config(
        args.config,
        repo_root=ROOT,
        require_enabled=not args.dry_run,
    )

    if args.dry_run:
        report = {
            "mode": "dry_run",
            "config_name": cfg.config_name,
            "enabled": cfg.enabled,
            "approval_status": cfg.approval_status,
            "model_name": model_cfg["model_name"],
            "sequence_length": cfg.sequence_length,
            "global_batch_tokens": cfg.global_batch_tokens(),
            "target_token_budget": cfg.target_token_budget,
            "max_steps": cfg.max_steps,
            "distributed_mode": cfg.distributed_mode,
            "cloud_bucket": cfg.cloud_bucket,
            "training_executed": False,
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if args.confirm_pretraining != PRETRAIN_CONFIRM_PHRASE:
        raise PermissionError(
            f"Pretraining launch blocked: pass --confirm-pretraining {PRETRAIN_CONFIRM_PHRASE!r}"
        )
    if not cfg.tokenizer_sha256:
        raise ValueError("Production training config must pin a non-empty tokenizer_sha256")

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != cfg.world_size_target:
        raise RuntimeError(
            f"Detected world_size={world_size} does not match configured "
            f"world_size_target={cfg.world_size_target}; refusing launch."
        )

    # Verify tokenizer + tokenized shards + registry approval of every source dataset.
    _, tok_meta = verify_tokenizer_artifact(
        cfg.tokenizer_dir,
        expected_sha256=cfg.tokenizer_sha256,
        expected_vocab_size=int(model_cfg["vocab_size"]),
    )
    shards_manifest = verify_tokenized_manifest(
        cfg.tokenized_manifest_path,
        expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
        expected_sequence_length=cfg.sequence_length,
        expected_vocab_size=int(model_cfg["vocab_size"]),
    )
    source_ids = shards_manifest.get("source_dataset_ids") or []
    if not source_ids:
        raise PermissionError("Tokenized manifest lists no approved source_dataset_ids")
    for ds_id in source_ids:
        require_approved_dataset(ds_id)

    storage_backend = None
    if args.allow_cloud_upload:
        storage_backend = GatedGCSStorageBackend(
            cfg.cloud_bucket,
            allow_cloud_upload=True,
            confirm_phrase=args.confirm_cloud_upload,
        )

    if cfg.distributed_mode in {"ddp", "fsdp"} and world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()

    try:
        summary = run_pretraining_loop(
            cfg,
            model_cfg,
            expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
            resume_from=args.resume_from,
            storage_backend=storage_backend,
            retention_policy=RetentionPolicy(),
            rank=rank,
            world_size=world_size,
            num_workers=args.num_workers,
            synthetic_test_mode=False,
        )
        if rank == 0:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
