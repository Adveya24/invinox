# Training Readiness Gate

**Script:** `scripts/training_readiness.py` | **Tests:** `tests/test_training_readiness.py`

## Command

```bash
python3 -m scripts.training_readiness
```

## Readiness Dimensions Reported

1. **`code_readiness`:** Verifies all required model, pipeline, tokenizer, dataloader, distributed trainer, storage, and evaluation modules exist.
2. **`rights_approval_readiness`:** Audits all 11 entries in `configs/dataset_registry.json` via `validate_training_readiness()`.
3. **`data_readiness`:** Verifies tokenizer artifact SHA-256, tokenized shard manifest + per-shard SHA-256 integrity, and presence of privacy/dedup/language reports.
4. **`compute_readiness`:** Checks training config enabled/approval state, target bucket/region (`gs://invinox-research-adveya24-2026` in `ASIA-SOUTH1`), and optional passive `gcloud` auth probe (`--probe-gcloud`).
5. **`full_pretraining_launch_readiness`:** Remains **`BLOCKED`** unless all four dimensions above are `READY`.

> **Important:** `code_readiness: READY` never implies permission to ingest real datasets or launch 3.087B pretraining.
