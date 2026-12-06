# Distributed Training Architecture

**Modules:** `training/trainer.py`, `training/config.py`, `scripts/train_invinox.py`, `configs/training/*.json`, `tests/test_training_system.py`

## Capabilities

- **Modes:** Single device (CPU / CUDA), `ddp` (`DistributedDataParallel`), and `fsdp` (`FullyShardedDataParallel` wrapping `TransformerBlock` with `ShardingStrategy.FULL_SHARD`).
- **Memory & Precision:** Non-reentrant activation checkpointing on `TransformerBlock`, `bf16` (native Ampere/Ada/Hopper), `fp16` + `GradScaler` (for T4 engineering tests), and `fp32`.
- **Optimization & Safety:** AdamW, linear warmup + cosine LR decay, gradient accumulation with `no_sync()` on intermediate micro-steps, gradient clipping, and fail-closed NaN/Inf detection on loss and gradient norm.
- **Hard Execution Gate:** `scripts/train_invinox.py` and `run_pretraining_loop` refuse to train unless `enabled=true`, `approval_status="approved"`, `--confirm-pretraining "AUTHORIZE INVINOX PRETRAINING"`, detected `world_size == world_size_target`, native GPU hardware matches requested mixed precision (no silent BF16 emulation), `tokenizer_sha256` is pinned and matches, resume checkpoint `model_config_hash`/`tokenizer_sha256`/`sequence_length` match, and every dataset in `tokenized_manifest.json` passes `require_approved_dataset()`.

## Dry-Run Command

```bash
python3 -m scripts.train_invinox --config configs/training/invinox_3b_pilot.json --dry-run
```
