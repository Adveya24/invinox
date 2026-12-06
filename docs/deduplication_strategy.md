# Deduplication Strategy

**Modules:** `data/deduplication.py`, `scripts/deduplicate_dataset.py`, `tests/test_deduplication.py`

## Design

1. **Normalization:** NFKC Unicode normalization + control-character removal + whitespace collapsing (`normalize_for_dedup`).
2. **Exact Deduplication:** Disk-backed SQLite `documents` table indexed on `exact_sha256`.
3. **Language-Aware Shingling:** Unicode-category word tokenizer (`tokenize_for_shingles`) keeping Indic combining marks/matras intact; builds `k`-word shingles (`shingle_size=4`).
4. **Short-Text Guard:** Documents with fewer than `min_tokens_for_near_dedup` (default `12`) tokens undergo exact SHA-256 deduplication only to prevent false positives on short messages.
5. **MinHash + LSH Banding:** Deterministic 128-permutation 64-bit MinHash signatures indexed into 16 LSH bands in SQLite (`lsh_buckets`), partitioned by script when `isolate_by_script=True`. Candidate pairs are verified by estimated Jaccard similarity (`>= 0.70`) and merged via Union-Find.
6. **Cross-Source Provenance & Leakage-Free Splitting:** Outputs `dedup_provenance.jsonl` (identifying cross-source clusters) and assigns every cluster to `train`, `validation`, or `test` (`98/1/1` by cluster SHA-256 digest) so near-duplicates never leak across splits.

## Commands & Limitations

```bash
python3 -m scripts.deduplicate_dataset --dataset-id fineweb-edu --input screened.jsonl --output-dir dedup_out
python3 -m unittest discover -s tests -p "test_deduplication.py" -v
```

- **False negatives:** Heavy paraphrases with low 4-gram overlap may not trigger LSH.
- **False positives:** Shared boilerplate headers across otherwise distinct pages can increase Jaccard overlap.
