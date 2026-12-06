# Training Readiness Gate

**Script:** `scripts/training_readiness.py` | **Tests:** `tests/test_training_readiness.py`

## Command

```bash
python3 -m scripts.training_readiness
```

## Readiness Dimensions Reported

1. **`code_readiness`:** Verifies all required model, pipeline, tokenizer, dataloader, distributed trainer, storage, and evaluation modules exist.
2. **`rights_approval_readiness`:** Verifies every dataset ID listed in `tokenized_manifest.json["source_dataset_ids"]` is training-approved via `validate_training_readiness()`, without requiring unused registered datasets to be approved.
3. **`data_readiness`:** Verifies tokenizer artifact SHA-256, tokenized shard manifest + per-shard SHA-256 integrity, and schema/hash/document-count consistency of privacy, deduplication, and language reports.
4. **`compute_readiness`:** Verifies an enabled/approved training config with pinned `tokenizer_sha256`, target bucket/region (`gs://invinox-research-adveya24-2026` in `ASIA-SOUTH1`), and an explicit read-only `--compute-attestation` JSON confirming billing, GPU quota, IAM, and world size.
5. **`full_pretraining_launch_readiness`:** Remains **`BLOCKED`** unless all four dimensions above are `READY` and explicit owner launch authorization is confirmed.

> **Important:** `code_readiness: READY` never implies permission to ingest real datasets or launch 3.087B pretraining.
