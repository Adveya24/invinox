# Invinox data preparation engine (v1)

**Status:** Offline canonical-record preparation engine; source-specific file readers are not yet implemented.  
**Network behaviour:** No HTTP requests, API calls or dataset downloads.

## Canonical JSONL contract

Each source reader will emit one JSON object per line:

```json
{
  "text": "Example text",
  "labels": {},
  "source": {
    "dataset_id": "fineweb-edu",
    "record_id": "source record identifier",
    "version": "immutable source version pin",
    "license_id": "recorded licence identifier",
    "source_url": "canonical source URL",
    "language": "en"
  }
}
```

For a classification example, `labels` must contain the source label, for example `{"class":"spam"}`. For ordinary pretraining, labels must be empty. Raw, unnormalised records do not satisfy this interface.

## What the engine does

- Checks source dataset identity and immutable version on each record.
- Normalises Unicode and whitespace conservatively.
- Applies basic length, alphanumeric-ratio and repeated-character quality checks.
- Calculates exact text SHA-256 and deduplicates using SQLite.
- Quarantines exact duplicate text with conflicting classification labels by excluding that digest from output.
- Adds Unicode script hints. These are NOT language identification; e.g. Devanagari may represent Hindi, Marathi, Sanskrit or other languages.
- Writes deterministic train/validation/test splits.
- Writes a preparation manifest with input/output SHA-256, counts, script distribution, rejection reasons and source version.
- Does not include rejected source text in logs or reports.

## Pipeline modes

### Pretraining
Configured text candidates only: FineWeb-Edu, Wikipedia, IndicCorpV2, OpenStax and Project Gutenberg. Labels are rejected. Default minimum length is 100 characters. Hash-based deterministic split is 98% training, 1% validation, 1% test.

### Classification
Currently only UCI SMS Spam and Phishing Email Curated Datasets. Labels are mandatory. Default minimum text length is one character. Deduplication occurs before a deterministic per-label 80/10/10 split; very small labels may have no validation sample.

### Structured retrieval
CISA KEV, NVD, data.gov.in and World Bank are deliberately blocked from flattening into language-model text. They require structured source-specific readers, schema validators and retrieval-index manifests. Those are separate future modules.

## Run offline tests

```bash
python -m unittest discover -s tests -p "test_preparation.py" -v
```

## Run the real-data preparation CLI (blocked until approvals)

```bash
python -m scripts.prepare_dataset \
  --dataset-id fineweb-edu \
  --purpose pretraining \
  --input /path/to/approved/canonical.jsonl \
  --output-dir /path/to/prepared/fineweb-edu
```

The CLI calls `require_ingestion_authorized()` before it opens the input file. It requires cleared rights review, acquisition recorded, a pinned source version, a file manifest SHA-256 and explicit ingestion authorisation. All current Invinox candidates fail this gate, as intended.

## Important limitation

This is not yet a reader for raw Parquet, MediaWiki XML, UCI TSV, phishing CSVs, NVD JSON, government APIs, World Bank API responses, textbooks or ebooks. The next development step is to implement and test those source-format readers one at a time. Source readers must never fetch data themselves until acquisition is explicitly authorised.


## Privacy limitation

This v1 pipeline does **not** perform automated personal-data detection or redaction. It preserves source text. Email addresses, phone numbers, names, signatures, account identifiers and other sensitive data may therefore remain in output. In particular, the phishing-email corpus must not be processed for downstream training until a separate privacy review and redaction step has been implemented and verified. Do not treat Unicode/script detection or general quality filtering as a privacy safeguard.
