"""Hard-gated pretraining CLI and genuine read-only preflight runner for Invinox."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.registry import DEFAULT_REGISTRY, require_approved_dataset
from data.tokenized_shards import verify_tokenized_manifest
from tokenizer.build import verify_tokenizer_artifact
from training.config import load_training_config
from training.storage import GCS_CONFIRM_PHRASE, GatedGCSStorageBackend, RetentionPolicy, _sha256_file
from training.trainer import compute_model_config_hash, run_pretraining_loop


PRETRAIN_CONFIRM_PHRASE = "AUTHORIZE INVINOX PRETRAINING"
SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")


def _resolve_path(path_str: str, repo_root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (repo_root / p)


def _preflight_resume_checkpoint(
    resume_dir: Path,
    *,
    model_cfg_hash: str,
    expected_tokenizer_sha256: str | None,
    expected_sequence_length: int,
) -> tuple[dict[str, Any], list[str]]:
    """Verify checkpoint manifest hashes and compatibility read-only (no tensor deserialization)."""
    blockers: list[str] = []
    manifest_path = resume_dir / "checkpoint_manifest.json"
    if not manifest_path.is_file():
        return {"available": False}, [f"Resume checkpoint_manifest.json missing in {resume_dir}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files") or {}
        if not isinstance(files, dict) or not files:
            raise ValueError("Malformed checkpoint_manifest.json files map")
        for name, info in files.items():
            fpath = resume_dir / name
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing checkpoint file: {fpath}")
            if fpath.stat().st_size != info["size_bytes"]:
                raise ValueError(f"Checkpoint byte size mismatch for {name}")
            if _sha256_file(fpath) != info["sha256"]:
                raise ValueError(f"Checkpoint SHA-256 mismatch for {name}")
        trainer_meta = json.loads((resume_dir / "trainer_state.json").read_text(encoding="utf-8"))
    except Exception as exc:
        return {"available": False}, [f"Resume checkpoint integrity check failed: {exc}"]

    tstate = trainer_meta.get("trainer_state") or {}
    if tstate.get("model_config_hash") and tstate["model_config_hash"] != model_cfg_hash:
        blockers.append("Resume checkpoint model_config_hash does not match current model config")
    if expected_tokenizer_sha256 and tstate.get("tokenizer_sha256") and tstate["tokenizer_sha256"] != expected_tokenizer_sha256:
        blockers.append("Resume checkpoint tokenizer_sha256 does not match current tokenizer")
    if tstate.get("sequence_length") is not None and int(tstate["sequence_length"]) != expected_sequence_length:
        blockers.append("Resume checkpoint sequence_length does not match current config")

    return {
        "available": len(blockers) == 0,
        "step": manifest.get("step"),
        "files_verified": len(files),
    }, blockers


def run_preflight_checks(
    config_path: str | Path,
    *,
    repo_root: str | Path = ROOT,
    registry_path: str | Path = DEFAULT_REGISTRY,
    resume_from: str | Path | None = None,
    detected_world_size: int | None = None,
    cuda_available: bool | None = None,
    bf16_supported: bool | None = None,
) -> dict[str, Any]:
    """Perform genuine read-only preflight validation matching the real launch path."""
    root = Path(repo_root)
    blockers: list[str] = []

    cfg, model_cfg = load_training_config(config_path, repo_root=root, require_enabled=False)
    model_cfg_hash = compute_model_config_hash(model_cfg)

    config_blockers: list[str] = []
    if not cfg.enabled or cfg.approval_status != "approved":
        config_blockers.append(
            f"Training config '{cfg.config_name}' is not enabled/approved "
            f"(enabled={cfg.enabled}, approval_status={cfg.approval_status!r})"
        )
    if not SHA256_RE.fullmatch(cfg.tokenizer_sha256 or ""):
        config_blockers.append("Training config tokenizer_sha256 must be pinned to a 64-character SHA-256")
    blockers.extend(config_blockers)

    # 1. Tokenizer verification
    tok_dir = _resolve_path(cfg.tokenizer_dir, root)
    tok_info: dict[str, Any] = {"verified": False, "path": str(tok_dir), "sha256": None}
    verified_tok_sha: str | None = cfg.tokenizer_sha256 if SHA256_RE.fullmatch(cfg.tokenizer_sha256 or "") else None
    try:
        _, tok_meta = verify_tokenizer_artifact(
            tok_dir,
            expected_sha256=verified_tok_sha,
            expected_vocab_size=int(model_cfg["vocab_size"]),
        )
        tok_info = {
            "verified": True,
            "path": str(tok_dir),
            "version": tok_meta.get("version"),
            "actual_vocab_size": tok_meta.get("actual_vocab_size"),
            "sha256": tok_meta["tokenizer_sha256"],
        }
        verified_tok_sha = tok_meta["tokenizer_sha256"]
    except Exception as exc:
        tok_info["error"] = str(exc)
        blockers.append(f"Tokenizer check failed: {exc}")

    # 2. Tokenized manifest + shard SHA-256 verification
    shards_path = _resolve_path(cfg.tokenized_manifest_path, root)
    shards_info: dict[str, Any] = {"verified": False, "path": str(shards_path)}
    source_ids: list[str] = []
    try:
        manifest = verify_tokenized_manifest(
            shards_path,
            expected_tokenizer_sha256=verified_tok_sha,
            expected_sequence_length=cfg.sequence_length,
            expected_vocab_size=int(model_cfg["vocab_size"]),
        )
        source_ids = list(manifest.get("source_dataset_ids") or [])
        shards_info = {
            "verified": True,
            "path": str(shards_path),
            "sequence_length": manifest.get("sequence_length"),
            "vocab_size": manifest.get("vocab_size"),
            "total_tokens": manifest.get("total_tokens"),
            "shards_count": len(manifest.get("shards") or []),
            "source_dataset_ids": source_ids,
        }
    except Exception as exc:
        shards_info["error"] = str(exc)
        blockers.append(f"Tokenized manifest check failed: {exc}")

    # 3. Registry approval checks for every source dataset in the tokenized manifest
    registry_info: dict[str, Any] = {
        "verified": False,
        "registry_path": str(registry_path),
        "source_dataset_ids": source_ids,
        "approved_dataset_ids": [],
        "unapproved_reasons": {},
    }
    if not source_ids:
        msg = "Tokenized manifest lists no source_dataset_ids to verify against registry"
        registry_info["unapproved_reasons"]["_manifest"] = msg
        blockers.append(msg)
    else:
        approved_ds: list[str] = []
        unapproved_ds: dict[str, str] = {}
        for ds_id in source_ids:
            try:
                require_approved_dataset(ds_id, path=registry_path)
                approved_ds.append(ds_id)
            except (PermissionError, ValueError) as exc:
                unapproved_ds[ds_id] = str(exc)
                blockers.append(f"Registry approval check failed for '{ds_id}': {exc}")
        registry_info["approved_dataset_ids"] = approved_ds
        registry_info["unapproved_reasons"] = unapproved_ds
        registry_info["verified"] = len(unapproved_ds) == 0 and len(approved_ds) == len(source_ids)

    # 4. Topology & hardware capability checks
    ws = int(os.environ.get("WORLD_SIZE", "1")) if detected_world_size is None else int(detected_world_size)
    cuda_ok = torch.cuda.is_available() if cuda_available is None else bool(cuda_available)
    bf16_ok = (
        (cuda_ok and torch.cuda.is_bf16_supported(including_emulation=False))
        if bf16_supported is None
        else bool(bf16_supported)
    )
    topo_blockers: list[str] = []
    if ws != cfg.world_size_target:
        topo_blockers.append(
            f"Detected world_size={ws} does not match configured world_size_target={cfg.world_size_target}"
        )
    if cfg.distributed_mode == "fsdp" and not cuda_ok:
        topo_blockers.append("distributed_mode='fsdp' requires CUDA devices, but CUDA is unavailable")
    if cfg.mixed_precision == "bf16" and not (cuda_ok and bf16_ok):
        topo_blockers.append("mixed_precision='bf16' requires native CUDA BF16 support (no silent emulation)")
    if cfg.mixed_precision == "fp16" and not cuda_ok:
        topo_blockers.append("mixed_precision='fp16' requires a CUDA device")
    blockers.extend(topo_blockers)

    topo_info = {
        "verified": len(topo_blockers) == 0,
        "detected_world_size": ws,
        "world_size_target": cfg.world_size_target,
        "distributed_mode": cfg.distributed_mode,
        "mixed_precision": cfg.mixed_precision,
        "cuda_available": cuda_ok,
        "native_bf16_supported": bf16_ok,
    }

    # 5. Optional resume checkpoint check
    resume_info: dict[str, Any] = {"requested": resume_from is not None}
    if resume_from is not None:
        r_info, r_blockers = _preflight_resume_checkpoint(
            Path(resume_from),
            model_cfg_hash=model_cfg_hash,
            expected_tokenizer_sha256=verified_tok_sha,
            expected_sequence_length=cfg.sequence_length,
        )
        resume_info.update(r_info)
        blockers.extend(r_blockers)

    status = "READY" if not blockers else "BLOCKED"
    return {
        "mode": "dry_run",
        "status": status,
        "training_executed": False,
        "config_name": cfg.config_name,
        "enabled": cfg.enabled,
        "approval_status": cfg.approval_status,
        "model_name": model_cfg["model_name"],
        "model_config_hash": model_cfg_hash,
        "sequence_length": cfg.sequence_length,
        "global_batch_tokens": cfg.global_batch_tokens(),
        "target_token_budget": cfg.target_token_budget,
        "max_steps": cfg.max_steps,
        "cloud_bucket": cfg.cloud_bucket,
        "blockers": blockers,
        "checks": {
            "training_config": {
                "verified": len(config_blockers) == 0,
                "enabled": cfg.enabled,
                "approval_status": cfg.approval_status,
                "tokenizer_sha256_pinned": SHA256_RE.fullmatch(cfg.tokenizer_sha256 or "") is not None,
            },
            "tokenizer": tok_info,
            "tokenized_manifest": shards_info,
            "registry_approvals": registry_info,
            "topology_and_precision": topo_info,
            "resume_checkpoint": resume_info,
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Invinox gated distributed pretraining runner."
    )
    parser.add_argument("--config", required=True, help="Path to versioned training config JSON")
    parser.add_argument("--resume-from", help="Optional checkpoint directory to resume from")
    parser.add_argument("--dry-run", action="store_true", help="Perform genuine read-only preflight validation without training")
    parser.add_argument("--confirm-pretraining", default="", help=f"Must equal {PRETRAIN_CONFIRM_PHRASE!r} to execute real training")
    parser.add_argument("--allow-cloud-upload", action="store_true")
    parser.add_argument("--confirm-cloud-upload", default="")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    if args.dry_run:
        report = run_preflight_checks(
            args.config,
            repo_root=ROOT,
            registry_path=DEFAULT_REGISTRY,
            resume_from=args.resume_from,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    cfg, model_cfg = load_training_config(
        args.config,
        repo_root=ROOT,
        require_enabled=True,
    )

    if args.confirm_pretraining != PRETRAIN_CONFIRM_PHRASE:
        raise PermissionError(
            f"Pretraining launch blocked: pass --confirm-pretraining {PRETRAIN_CONFIRM_PHRASE!r}"
        )
    if not SHA256_RE.fullmatch(cfg.tokenizer_sha256 or ""):
        raise ValueError("Production training config must pin a non-empty 64-char tokenizer_sha256")

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != cfg.world_size_target:
        raise RuntimeError(
            f"Detected world_size={world_size} does not match configured "
            f"world_size_target={cfg.world_size_target}; refusing launch."
        )

    tok_dir = _resolve_path(cfg.tokenizer_dir, ROOT)
    shards_path = _resolve_path(cfg.tokenized_manifest_path, ROOT)
    _, tok_meta = verify_tokenizer_artifact(
        tok_dir,
        expected_sha256=cfg.tokenizer_sha256,
        expected_vocab_size=int(model_cfg["vocab_size"]),
    )
    shards_manifest = verify_tokenized_manifest(
        shards_path,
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
