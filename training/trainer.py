"""Production-structured distributed pretraining engine for Invinox.

Supports single-device (CPU / CUDA), DDP, and FSDP with activation
checkpointing, mixed precision (BF16 / FP16+GradScaler / FP32), gradient
accumulation, warmup+cosine LR schedule, NaN/Inf fail-closed checks,
graceful SIGTERM/SIGINT checkpointing, and resumable state restoration.

Real pretraining execution MUST pass the registry and confirmation gates in
``scripts/train_invinox.py``.
"""
from __future__ import annotations

from contextlib import nullcontext
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    FullOptimStateDictConfig,
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel as DDP

from data.registry import DEFAULT_REGISTRY, require_approved_dataset
from data.tokenized_shards import verify_tokenized_manifest
from model.transformer import InvinoxForCausalLM, TransformerBlock
from training.config import TrainingConfig
from training.dataloader import build_dataloader
from training.storage import (
    ObjectStorageBackend,
    RetentionPolicy,
    apply_checkpoint_retention,
    save_checkpoint_atomic,
    verify_and_load_checkpoint,
)


def apply_invinox_activation_checkpointing(model: nn.Module) -> None:
    """Wrap every ``TransformerBlock`` with non-reentrant activation checkpointing."""
    wrapper_fn = partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
    apply_activation_checkpointing(
        model,
        checkpoint_wrapper_fn=wrapper_fn,
        check_fn=lambda submodule: isinstance(submodule, TransformerBlock),
    )


def _cosine_lr_multiplier(step: int, *, warmup_steps: int, max_steps: int, min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    remaining = max(1, max_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(remaining)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def _extract_model_and_optimizer_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    distributed_mode: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if distributed_mode == "fsdp":
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        optim_policy = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy, optim_policy):
            model_state = model.state_dict()
            optim_state = FSDP.optim_state_dict(model, optimizer)
        return model_state, optim_state
    raw_model = model.module if isinstance(model, DDP) else model
    return raw_model.state_dict(), optimizer.state_dict()


def _load_model_and_optimizer_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    payload: dict[str, Any],
    distributed_mode: str,
) -> None:
    if distributed_mode == "fsdp":
        load_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        optim_policy = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, load_policy, optim_policy):
            model.load_state_dict(payload["model"])
            sharded_opt = FSDP.optim_state_dict_to_load(model, optimizer, payload["optimizer"])
            optimizer.load_state_dict(sharded_opt)
        return
    raw_model = model.module if isinstance(model, DDP) else model
    raw_model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])


def compute_model_config_hash(model_cfg: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(model_cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@torch.no_grad()
def evaluate_validation_loss(
    model: nn.Module,
    val_loader: Any,
    *,
    vocab_size: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for idx, batch in enumerate(val_loader):
        if max_batches is not None and idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        ctx = (
            torch.autocast(device_type=device.type, dtype=autocast_dtype)
            if autocast_dtype is not None
            else nullcontext()
        )
        with ctx:
            logits = model(input_ids)
            loss_sum = F.cross_entropy(
                logits.float().reshape(-1, vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
        valid_tokens = int((labels != -100).sum().item())
        if valid_tokens > 0:
            total_loss += float(loss_sum.item())
            total_tokens += valid_tokens

    if dist.is_available() and dist.is_initialized():
        stats_tensor = torch.tensor([total_loss, float(total_tokens)], device=device, dtype=torch.float64)
        dist.all_reduce(stats_tensor, op=dist.ReduceOp.SUM)
        total_loss = float(stats_tensor[0].item())
        total_tokens = int(stats_tensor[1].item())

    model.train()
    mean_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(mean_loss, 20.0))
    return {"val_loss": mean_loss, "val_perplexity": ppl, "val_tokens": float(total_tokens)}


def run_pretraining_loop(
    train_cfg: TrainingConfig,
    model_cfg: dict[str, Any],
    *,
    expected_tokenizer_sha256: str | None = None,
    resume_from: str | Path | None = None,
    storage_backend: ObjectStorageBackend | None = None,
    retention_policy: RetentionPolicy | None = None,
    verify_shard_hashes: bool = True,
    max_val_batches: int | None = 16,
    rank: int = 0,
    world_size: int = 1,
    device: torch.device | None = None,
    num_workers: int = 0,
    registry_path: str | Path = DEFAULT_REGISTRY,
    max_consecutive_overflows: int = 20,
    stop_after_steps: int | None = None,
    synthetic_test_mode: bool = False,
) -> dict[str, Any]:
    """Execute the Invinox causal-LM training loop.

    Unless ``synthetic_test_mode=True`` (reserved strictly for automated tiny-model
    tests), ``train_cfg.enabled`` must be ``True``, ``world_size`` must match
    ``train_cfg.world_size_target``, native precision hardware must exist, and
    every dataset in the tokenized manifest must be training-approved.
    """
    if not synthetic_test_mode:
        if not train_cfg.enabled or train_cfg.approval_status != "approved":
            raise PermissionError("Refusing to run pretraining loop on disabled/unapproved TrainingConfig")
        if world_size != train_cfg.world_size_target:
            raise RuntimeError(
                f"Detected world_size={world_size} does not match configured "
                f"world_size_target={train_cfg.world_size_target}; refusing launch."
            )
        if not expected_tokenizer_sha256:
            raise ValueError("Production pretraining requires an explicit pinned expected_tokenizer_sha256")
        manifest = verify_tokenized_manifest(
            train_cfg.tokenized_manifest_path,
            expected_tokenizer_sha256=expected_tokenizer_sha256,
            expected_sequence_length=train_cfg.sequence_length,
            expected_vocab_size=int(model_cfg["vocab_size"]),
        )
        source_ids = manifest.get("source_dataset_ids") or []
        if not source_ids:
            raise PermissionError("Tokenized manifest lists no approved source_dataset_ids")
        for ds_id in source_ids:
            require_approved_dataset(ds_id, path=registry_path)

    torch.manual_seed(train_cfg.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(train_cfg.seed + rank)

    if device is None:
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")

    if train_cfg.mixed_precision == "bf16":
        if device.type != "cuda":
            if not synthetic_test_mode:
                raise RuntimeError("Config requested bf16, but no CUDA device is active")
            autocast_dtype: torch.dtype | None = None
        else:
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("Config requested bf16, but current CUDA device does not support native BF16")
            autocast_dtype = torch.bfloat16
    elif train_cfg.mixed_precision == "fp16":
        if device.type != "cuda":
            if not synthetic_test_mode:
                raise RuntimeError("Config requested fp16, but no CUDA device is active")
            autocast_dtype = None
        else:
            autocast_dtype = torch.float16
    elif train_cfg.mixed_precision == "fp32":
        autocast_dtype = None
    else:
        raise ValueError(f"Unsupported mixed_precision {train_cfg.mixed_precision!r}")

    use_grad_scaler = device.type == "cuda" and autocast_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    model: nn.Module = InvinoxForCausalLM(model_cfg).to(device)
    if train_cfg.activation_checkpointing:
        apply_invinox_activation_checkpointing(model)

    if train_cfg.distributed_mode == "ddp":
        if not (dist.is_available() and dist.is_initialized()):
            raise RuntimeError("distributed_mode='ddp' requires torch.distributed to be initialized")
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    elif train_cfg.distributed_mode == "fsdp":
        if device.type != "cuda":
            raise RuntimeError("FSDP requires CUDA devices; use distributed_mode='ddp' or 'none' on CPU")
        if not (dist.is_available() and dist.is_initialized()):
            raise RuntimeError("distributed_mode='fsdp' requires torch.distributed to be initialized")
        auto_wrap = partial(transformer_auto_wrap_policy, transformer_layer_cls={TransformerBlock})
        mp_policy = (
            MixedPrecision(param_dtype=autocast_dtype, reduce_dtype=torch.float32, buffer_dtype=autocast_dtype)
            if autocast_dtype is not None
            else None
        )
        model = FSDP(
            model,
            auto_wrap_policy=auto_wrap,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=mp_policy,
            device_id=device if device.type == "cuda" else None,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        betas=(train_cfg.beta1, train_cfg.beta2),
        weight_decay=train_cfg.weight_decay,
    )
    min_ratio = train_cfg.min_learning_rate / train_cfg.learning_rate
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_multiplier(
            s,
            warmup_steps=train_cfg.warmup_steps,
            max_steps=train_cfg.max_steps,
            min_ratio=min_ratio,
        ),
    )

    train_loader, train_sampler, _ = build_dataloader(
        train_cfg.tokenized_manifest_path,
        "train",
        model_config=model_cfg,
        batch_size=train_cfg.micro_batch_size,
        expected_tokenizer_sha256=expected_tokenizer_sha256,
        seed=train_cfg.seed,
        rank=rank,
        world_size=world_size,
        num_workers=num_workers,
        verify_hashes=verify_shard_hashes,
    )
    val_loader, _, _ = build_dataloader(
        train_cfg.tokenized_manifest_path,
        "validation",
        model_config=model_cfg,
        batch_size=train_cfg.micro_batch_size,
        expected_tokenizer_sha256=expected_tokenizer_sha256,
        seed=train_cfg.seed,
        rank=rank,
        world_size=world_size,
        num_workers=0,
        shuffle=False,
        drop_last=False,
        verify_hashes=verify_shard_hashes,
    )

    model_cfg_hash = compute_model_config_hash(model_cfg)
    start_step = 0
    tokens_seen = 0
    overflow_count = 0
    consecutive_overflows = 0
    epoch = 0

    if resume_from is not None:
        payload = verify_and_load_checkpoint(resume_from, map_location="cpu", restore_rng=True)
        tmeta = payload["trainer_meta"]
        tstate = tmeta.get("trainer_state") or {}

        ckpt_model_hash = tstate.get("model_config_hash")
        if ckpt_model_hash and ckpt_model_hash != model_cfg_hash:
            raise ValueError(
                f"Checkpoint model_config_hash mismatch: {ckpt_model_hash} != {model_cfg_hash}"
            )
        ckpt_tok_sha = tstate.get("tokenizer_sha256")
        if expected_tokenizer_sha256 and ckpt_tok_sha and ckpt_tok_sha != expected_tokenizer_sha256:
            raise ValueError(
                f"Checkpoint tokenizer_sha256 mismatch: {ckpt_tok_sha} != {expected_tokenizer_sha256}"
            )
        ckpt_seq_len = tstate.get("sequence_length")
        if ckpt_seq_len is not None and int(ckpt_seq_len) != train_cfg.sequence_length:
            raise ValueError(
                f"Checkpoint sequence_length mismatch: {ckpt_seq_len} != {train_cfg.sequence_length}"
            )

        _load_model_and_optimizer_state(model, optimizer, payload, train_cfg.distributed_mode)
        if payload["scheduler"] is not None:
            scheduler.load_state_dict(payload["scheduler"])
        if payload["scaler"] is not None and use_grad_scaler:
            scaler.load_state_dict(payload["scaler"])

        start_step = int(payload["step"])
        tokens_seen = int(tstate.get("tokens_seen", 0))
        overflow_count = int(tstate.get("overflow_count", 0))
        epoch = int(tstate.get("epoch", 0))
        if "sampler_state" in tstate:
            train_sampler.load_state_dict(tstate["sampler_state"])
            epoch = train_sampler.epoch
        # Do NOT call train_sampler.set_epoch(epoch) after load_state_dict; that would zero sample_offset!
    else:
        train_sampler.set_epoch(epoch)

    samples_consumed_in_epoch = train_sampler.sample_offset
    data_iter = iter(train_loader)

    interrupted = {"flag": False}
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _handle_signal(_signum, _frame):
        interrupted["flag"] = True

    try:
        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)
    except ValueError:
        pass

    vocab_size = int(model_cfg["vocab_size"])
    ckpt_root = Path(train_cfg.checkpoint_dir)
    history: list[dict[str, Any]] = []
    latest_val: dict[str, float] | None = None
    last_ckpt_path: Path | None = None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    end_step = (
        min(train_cfg.max_steps, start_step + stop_after_steps)
        if stop_after_steps is not None
        else train_cfg.max_steps
    )
    model.train()
    try:
        for step in range(start_step, end_step):
            if interrupted["flag"]:
                break
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            step_tokens = 0

            for micro_idx in range(train_cfg.gradient_accumulation_steps):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    epoch += 1
                    train_sampler.set_epoch(epoch)
                    samples_consumed_in_epoch = 0
                    data_iter = iter(train_loader)
                    batch = next(data_iter)

                samples_consumed_in_epoch += int(batch["input_ids"].shape[0])
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)

                sync_ctx = (
                    model.no_sync()
                    if isinstance(model, (DDP, FSDP)) and micro_idx + 1 < train_cfg.gradient_accumulation_steps
                    else nullcontext()
                )
                with sync_ctx:
                    amp_ctx = (
                        torch.autocast(device_type=device.type, dtype=autocast_dtype)
                        if autocast_dtype is not None
                        else nullcontext()
                    )
                    with amp_ctx:
                        logits = model(input_ids)
                        raw_loss = F.cross_entropy(
                            logits.float().reshape(-1, vocab_size),
                            labels.reshape(-1),
                            ignore_index=-100,
                        )
                    if not torch.isfinite(raw_loss):
                        raise RuntimeError(f"Non-finite training loss at step {step + 1}: {raw_loss.item()}")
                    scaled_loss = raw_loss / float(train_cfg.gradient_accumulation_steps)
                    if use_grad_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                accum_loss += float(raw_loss.item()) / float(train_cfg.gradient_accumulation_steps)
                step_tokens += int((labels != -100).sum().item())

            if use_grad_scaler:
                prev_scale = scaler.get_scale()
                scaler.unscale_(optimizer)
            else:
                prev_scale = 1.0

            if train_cfg.distributed_mode == "fsdp":
                grad_norm = float(model.clip_grad_norm_(train_cfg.grad_clip))  # type: ignore[operator]
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip))

            if not use_grad_scaler and not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite gradient norm at step {step + 1}: {grad_norm}")

            if use_grad_scaler:
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < prev_scale:
                    overflow_count += 1
                    consecutive_overflows += 1
                    if consecutive_overflows > max_consecutive_overflows:
                        raise RuntimeError(
                            f"Exceeded {max_consecutive_overflows} consecutive FP16 gradient overflows at step {step + 1}"
                        )
                else:
                    consecutive_overflows = 0
                    scheduler.step()
            else:
                consecutive_overflows = 0
                optimizer.step()
                scheduler.step()

            dt = max(1e-6, time.perf_counter() - t0)
            tokens_seen += step_tokens * world_size
            tps = (step_tokens * world_size) / dt
            next_step = step + 1

            record: dict[str, Any] = {
                "step": next_step,
                "train_loss": round(accum_loss, 6),
                "train_perplexity": round(math.exp(min(accum_loss, 20.0)), 4),
                "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else None,
                "lr": scheduler.get_last_lr()[0],
                "tokens_per_sec": round(tps, 2),
                "tokens_seen": tokens_seen,
                "overflow_count": overflow_count,
            }

            if next_step % train_cfg.eval_interval == 0 or next_step == end_step:
                latest_val = evaluate_validation_loss(
                    model,
                    val_loader,
                    vocab_size=vocab_size,
                    device=device,
                    autocast_dtype=autocast_dtype,
                    max_batches=max_val_batches,
                )
                record.update({k: round(v, 6) for k, v in latest_val.items()})

            if (
                next_step % train_cfg.checkpoint_interval == 0
                or next_step == end_step
                or interrupted["flag"]
            ):
                m_state, o_state = _extract_model_and_optimizer_state(model, optimizer, train_cfg.distributed_mode)
                if rank == 0 and m_state is not None and o_state is not None:
                    train_sampler.sample_offset = samples_consumed_in_epoch
                    last_ckpt_path = save_checkpoint_atomic(
                        ckpt_root,
                        step=next_step,
                        model_state=m_state,
                        optimizer_state=o_state,
                        scheduler_state=scheduler.state_dict(),
                        scaler_state=scaler.state_dict() if use_grad_scaler else None,
                        trainer_state={
                            "epoch": epoch,
                            "tokens_seen": tokens_seen,
                            "overflow_count": overflow_count,
                            "model_config_hash": model_cfg_hash,
                            "tokenizer_sha256": expected_tokenizer_sha256,
                            "sequence_length": train_cfg.sequence_length,
                            "sampler_state": train_sampler.state_dict(),
                            "interrupted": interrupted["flag"],
                        },
                        val_loss=latest_val["val_loss"] if latest_val else None,
                        model_config=model_cfg,
                    )
                    if storage_backend is not None:
                        storage_backend.upload_directory(last_ckpt_path, f"checkpoints/{last_ckpt_path.name}")
                    if retention_policy is not None:
                        apply_checkpoint_retention(
                            ckpt_root,
                            retention_policy,
                            storage_backend=storage_backend,
                            remote_root_prefix="checkpoints",
                        )
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()

            if next_step % train_cfg.log_interval == 0 or next_step == end_step:
                history.append(record)
    finally:
        try:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)
        except ValueError:
            pass

    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )
    summary = {
        "config_name": train_cfg.config_name,
        "steps_completed": history[-1]["step"] if history else start_step,
        "tokens_seen": tokens_seen,
        "overflow_count": overflow_count,
        "peak_gpu_memory_mb": peak_mem_mb,
        "latest_validation": latest_val,
        "last_checkpoint": str(last_ckpt_path) if last_ckpt_path else None,
        "interrupted": interrupted["flag"],
        "history": history,
    }
    if rank == 0:
        ckpt_root.mkdir(parents=True, exist_ok=True)
        (ckpt_root / "training_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return summary
