# Invinox source adapters

**Status:** Metadata-only adapter layer; no external dataset access implemented.

## Run the tests

```bash
python -m unittest discover -s tests -p "test_source_adapters.py" -v
```

## Purpose

`data/source_adapters.py` describes the expected source format, role, fields and handling notes for all eleven candidates. It does not download files, call APIs, read from GCS, or grant acquisition/ingestion/training approval.

## Adapter roles

- Base-text candidates: FineWeb-Edu, selected Wikipedia text, IndicCorpV2, conditionally OpenStax and Project Gutenberg.
- Specialist classifiers: UCI SMS Spam and the Phishing Email aggregation.
- Structured retrieval only: CISA KEV, NVD, data.gov.in and World Bank.

Structured records are deliberately not flattened into generic pretraining text. Their values, units, identifiers and dates should stay structured and source-attributed in a retrieval index.

## Data flow after future approvals

```text
approved source manifest
        |
source-specific reader (not implemented here)
        |
validate_source_record()
        |
source-specific parser / PII / safety checks
        |
normalize_text_record() for eligible text records only
        |
existing clean_deduplicate.py
        |
language-aware split and tokenization
        |
manifested shards + quality report
```

Before an actual reader is implemented for a provider, its source version, exact file selection and rights/acquisition approvals must be checked. No adapter is itself permission to access a source.

## Important limitations

- Wikipedia XML parsing, Parquet reading and PDF/HTML extraction require dedicated, tested readers.
- Phishing email records need per-source label mapping and privacy review; malicious URLs must remain inert.
- NVD and CISA schemas are structured records, not generic paragraphs.
- data.gov.in and World Bank must be configured at the resource/dataset/indicator level; there is no single common row schema.
- No online API clients or download functions are included.
