# Tokenizer Training and Readiness

**Modules:** `tokenizer/build.py`, `tokenizer/evaluate.py`, `scripts/train_tokenizer.py`, `tests/test_tokenizer_readiness.py`

## Design & Safeguards

- **Algorithm:** Byte-level BPE (`vocab_size=50000`, `ByteLevel(add_prefix_space=True)` pre-tokenizer & decoder, `TemplateProcessing` adding `<bos>` / `<eos>`).
- **Special Tokens:** `<unk>`, `<pad>`, `<bos>`, `<eos>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|tool|>`.
- **Registry Gate:** Production runs require `--approved-manifest` verified against `configs/dataset_registry.json` (`require_approved_dataset`) and SHA-256 input verification. Synthetic mechanics runs require explicit `--synthetic-fixture`.
- **Immutable Artifact Lock:** `save_tokenizer_artifact` writes `tokenizer.json` + `tokenizer_config.json` (with `tokenizer_sha256` and `immutable=True`) atomically and raises `FileExistsError` on overwrite attempts.
- **Evaluation (`tokenizer/evaluate.py`):** Verifies Unicode round-trip fidelity, Indic scripts, code, emojis, malformed replacement chars, ID bounds (`0 <= id < vocab_size`), zero `<unk>` emissions on ByteLevel BPE, and per-language token fertility.

## Commands

```bash
# Synthetic validation only:
python3 -m scripts.train_tokenizer --synthetic-fixture --input tests/sample_data.jsonl --vocab-size 512 --output /tmp/invinox-tok-test
# Production (blocked until real datasets are approved):
python3 -m scripts.train_tokenizer --approved-manifest approved_tokenizer_manifest.json --output artifacts/tokenizer
```
