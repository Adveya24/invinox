# Checkpoint Recovery and Cloud Storage

**Module:** `training/storage.py`, **Tests:** `tests/test_storage_checkpoint.py`

## Cloud Target & IAM

- **GCP Project:** `invinox`
- **GCS Bucket:** `gs://invinox-research-adveya24-2026` (`ASIA-SOUTH1`)
- **Service Account:** `invinox-trainer@invinox.iam.gserviceaccount.com`
- **Minimum IAM Role:** `roles/storage.objectUser` scoped to the bucket above (never broad `Owner`). No credentials are committed to Git.

## Atomic Checkpointing & Recovery

1. **Atomic Local Staging (`save_checkpoint_atomic`):** Writes `model.pt`, `optimizer.pt`, `scheduler.pt`, `scaler.pt` (when FP16), `rng_state.pt` (Python, NumPy, CPU & CUDA Torch), `trainer_state.json`, and `checkpoint_manifest.json` (containing SHA-256 + byte size of every file) into `.step_XXXXXXXX.partial` before atomic rename (`os.replace`) and pointer updates (`latest_checkpoint.json`, `best_checkpoint.json`).
2. **Integrity Verification (`verify_and_load_checkpoint`):** Verifies byte size and SHA-256 of every file in `checkpoint_manifest.json` before restoring tensors and RNG states.
3. **Gated GCS Sync (`GatedGCSStorageBackend`):** Refuses cloud upload or remote deletion unless `allow_cloud_upload=True` and `confirm_phrase="AUTHORIZE GCS UPLOAD"`.
4. **Retention & Preemption (`RetentionPolicy`, `SIGTERM`/`SIGINT`):** Keeps last $N$ checkpoints and best $K$ by validation loss; `SIGTERM`/`SIGINT` triggers clean checkpoint staging before exit.
