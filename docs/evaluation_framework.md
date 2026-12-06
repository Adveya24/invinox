# Evaluation Framework

**Modules:** `evaluation/metrics.py`, `evaluation/harness.py`, `scripts/evaluate_invinox.py`, `tests/test_evaluation.py`

## Components

1. **Data Quality Aggregator (`compute_data_quality_report`):** Summarizes exact/near duplicates, cross-source duplicate clusters, PII detections, quarantine rate, invalid records, language/source distributions, token fertility, average sequence length, and dropped/padded tokens.
2. **Split Leakage Verifier (`verify_no_split_leakage`):** Confirms zero overlap of `exact_sha256` or `dedup_cluster_id` across `train`, `validation`, and `test`.
3. **Model Perplexity & Throughput (`evaluate_perplexity_on_split`):** Evaluates only `validation` or `test` splits (blocks `train`), reporting loss, perplexity, tokens/sec, and peak GPU memory.
4. **Multiple-Choice Harness (`evaluate_multiple_choice_tasks`):** Scores prompts via continuation log-likelihood for future approved benchmarks without downloading external benchmarks or claiming unmeasured capabilities.
