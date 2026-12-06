# Invinox Pretraining Runbook

## Prerequisites (All Must Pass Before Launch)

1. Run readiness check:
   ```bash
   python3 -m scripts.training_readiness
   ```
2. Complete rights reviews, immutable pinning, acquisition manifests, ingestion, and training approvals in `configs/dataset_registry.json` via `scripts/datasets.py`.
3. Process approved sources through readers (`scripts/read_dataset.py`), Wikipedia AST renderer (`scripts/render_wikipedia.py`), privacy screening (`scripts/scan_privacy.py`), preparation (`scripts/prepare_dataset.py`), deduplication (`scripts/deduplicate_dataset.py`), and language balancing (`scripts/analyze_languages.py`).
4. Train and freeze the approved tokenizer (`scripts/train_tokenizer.py --approved-manifest ...`) and build verified packed shards (`scripts/build_tokenized_shards.py`).
5. Verify GCP billing, GPU quota (`8x A100-80GB` or `8x H100-80GB`), and `roles/storage.objectUser` on `gs://invinox-research-adveya24-2026`.
6. Review and enable `configs/training/invinox_3b_pilot.json` (`enabled: true`, `approval_status: "approved"`, populated `tokenizer_sha256`).

## Dry-Run & Pilot Launch Commands

```bash
# Always run dry-run first:
python3 -m scripts.train_invinox --config configs/training/invinox_3b_pilot.json --dry-run

# Single-node 8-GPU FSDP pilot (after explicit owner authorization):
torchrun --nproc_per_node=8 -m scripts.train_invinox \
  --config configs/training/invinox_3b_pilot.json \
  --confirm-pretraining "AUTHORIZE INVINOX PRETRAINING"
```

## Failure Modes

- **Disabled config / unapproved dataset:** Exits immediately with `PermissionError`.
- **Corrupt shard or checkpoint:** Exits immediately with `ValueError` on SHA-256 mismatch.
- **Non-finite loss / gradient norm:** Exits with `RuntimeError` without advancing optimizer step.
- **Preemption (`SIGTERM`):** Finishes current step, stages atomic checkpoint, and exits cleanly for `--resume-from`.
