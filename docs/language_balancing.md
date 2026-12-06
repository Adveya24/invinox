# Language Balancing

**Modules:** `data/language_balancing.py`, `scripts/analyze_languages.py`, `tests/test_language_id_and_balancing.py`

## Balancing Principles

1. **Preserve Natural Counts:** Always record natural document and token counts per language and per source alongside any resampled training schedule.
2. **Temperature-Smoothed Sampling ($p_i^\alpha$):** Configured via `BalancingConfig(alpha=0.5, max_upsample_factor=5.0)` plus optional `language_weight_overrides` and `source_weight_overrides`.
3. **Never Resample Validation/Test:** `split_distributions_unresampled` keeps validation and test splits untouched and independently measured.
4. **No Silent Drops:** Low-resource languages and `unknown` documents remain explicitly tracked (`unknown_language_fraction`).

## Command

```bash
python3 -m scripts.analyze_languages --dataset-id fineweb-edu indiccorp-v2 --input train.jsonl validation.jsonl --output language_report.json
```
