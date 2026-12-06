# Tokenized Binary Shards

**Modules:** `data/tokenized_shards.py`, `scripts/build_tokenized_shards.py`, `tests/test_tokenized_shards.py`

## Storage & Packing Contract

- **Chunk Length:** Each stored sequence has `chunk_length = sequence_length + 1` (e.g., `4097` for `4096` context) so `input_ids = chunk[:-1]` and `labels = chunk[1:]` yield exact length `4096` causal training sequences.
- **Dtype Selection (`select_token_dtype`):** Uses `uint16` strictly when `vocab_size <= 65535`; automatically selects `uint32` above `65535`.
- **Packing Policy:** `cross_document_packing=True` frames documents with `<bos> ... <eos>` and packs sequentially; `pad_final_remainder` controls whether a short trailing buffer is padded with `<pad>` or recorded in `dropped_tokens`.
- **Bounded-Memory External Shuffle:** For `train`, streams input into `shuffle_buckets` disk partition files (`O(1)` RAM) and shuffles each bucket through a fixed-capacity rolling buffer (`shuffle_buffer_docs`) without storing per-record offsets in RAM.
- **Exact Per-Shard Language Accounting:** Tracks token-level language spans across chunk and shard boundaries so `sum(shard["language_counts"].values()) + shard["padded_tokens"] == shard["num_tokens"]` holds for every shard.
- **Integrity & Resume:** Shards (`<split>-00000.bin` + `.idx`) and `tokenized_manifest.json` are written atomically via `.partial` files, with `.shard_builder_checkpoint.json` + `.pending_chunks.bin` enabling sub-split bucket-level resume producing byte-identical shards. `tokenized_manifest.json` refuses overwrite once created.
- **Verification:** `verify_tokenized_manifest` checks schema version, `tokenizer_sha256`, `sequence_length`, `vocab_size`, byte size, and SHA-256 for every shard.
