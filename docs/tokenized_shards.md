# Tokenized Binary Shards

**Modules:** `data/tokenized_shards.py`, `scripts/build_tokenized_shards.py`, `tests/test_tokenized_shards.py`

## Storage & Packing Contract

- **Chunk Length:** Each stored sequence has `chunk_length = sequence_length + 1` (e.g., `4097` for `4096` context) so `input_ids = chunk[:-1]` and `labels = chunk[1:]` yield exact length `4096` causal training sequences.
- **Dtype Selection (`select_token_dtype`):** Uses `uint16` strictly when `vocab_size <= 65535`; automatically selects `uint32` above `65535`.
- **Packing Policy:** `cross_document_packing=True` frames documents with `<bos> ... <eos>` and packs sequentially; `pad_final_remainder` controls whether a short trailing buffer is padded with `<pad>` or recorded in `dropped_tokens`.
- **Integrity & Resume:** Shards (`<split>-00000.bin` + `.idx`) and `tokenized_manifest.json` are written atomically via `.partial` files, with `.shard_builder_checkpoint.json` tracking completed splits and per-shard SHA-256 hashes. `tokenized_manifest.json` refuses overwrite once created.
- **Verification:** `verify_tokenized_manifest` checks schema version, `tokenizer_sha256`, `sequence_length`, `vocab_size`, byte size, and SHA-256 for every shard.
