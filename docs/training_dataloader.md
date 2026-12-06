# Training DataLoader

**Module:** `training/dataloader.py`, **Tests:** `tests/test_dataloader.py`

## Features

- `MemmapTokenShardDataset`: Lazily opens per-worker `np.memmap(..., mode="r")` slices over a single verified split (`train`, `validation`, or `test`) of `tokenized_manifest.json`.
- **Config Parity:** Validates `sequence_length == model_config["max_sequence_length"]` and `vocab_size <= model_config["vocab_size"]` before serving samples.
- **Causal Target Shifting & Pad Masking:** Returns `input_ids = chunk[:-1]`, `labels = chunk[1:]` (with `<pad>` mapped to `-100`), and `attention_mask = (input_ids != pad_id).long()`.
- **`ResumableDistributedSampler`:** Seeded deterministic permutation per epoch (`seed + epoch`), rank-aware slicing (`rank::world_size`), and `state_dict()` / `load_state_dict()` (`epoch`, `sample_offset`) for exact mid-epoch resume.
