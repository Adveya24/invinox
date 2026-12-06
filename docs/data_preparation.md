# Invinox data preparation engine (v1)

**Status:** Offline canonical-record preparation engine plus local readers for FineWeb-Edu Parquet, UCI SMS TSV and Wikimedia XML.  
**Network behaviour:** No HTTP requests, API calls or dataset downloads.

## Canonical JSONL contract

Each source reader emits one JSON object per line:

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

## Implemented source readers

- FineWeb-Edu Parquet: local, batch-streamed reader using PyArrow. Reads `text` plus allowlisted provenance/quality fields, and retains the educational score as metadata only. It never downloads shards or scans a repository.
- UCI SMS Spam: source-specific TSV reader; validates `ham`/`spam`, preserves the message body and emits classifier labels.
- Wikimedia pages-articles XML: streaming reader for XML, XML.BZ2 and XML.GZ; latest revision only; main namespace and non-redirect pages by default; raw wikitext is retained and explicitly tagged as not training-ready. The preparation engine rejects it until a later parser emits verified plain text.

All three readers produce canonical JSONL. FineWeb-Edu requires the optional dependency:

```bash
python -m pip install -r requirements-parquet.txt
```

FineWeb reader tests use synthetic batches and do not require PyArrow to be installed. The ingestion CLI refuses to proceed unless the dataset has passed the existing registry ingestion gate and the local source file matches a SHA-256-pinned acquisition manifest.

## Acquisition manifest contract

The manifest itself must have the SHA-256 recorded in `files_manifest_sha256` in the registry. It declares the dataset ID, pinned source version and exact source files. Every selected input is matched to exactly one manifest entry by basename and then verified using byte size and SHA-256. The local manifest is supplied explicitly; this tool does not fetch it from a URI.

Schema:

```json
{
  "schema_version": 1,
  "dataset_id": "uci-sms-spam",
  "source_version": "immutable-release-or-revision",
  "source_file_selection": "SMSSpamCollection",
  "files": [
    {
      "path": "SMSSpamCollection",
      "size_bytes": 123456,
      "sha256": "64-character-file-sha256"
    }
  ]
}
```

## What the preparation engine does

- Checks source dataset identity and immutable version on each canonical record.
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

**Privacy hold:** The Phishing Email corpus must not be processed until a separate privacy-screening and redaction stage has been implemented and verified. The present pipeline does not automatically detect or redact personal information.

### Structured retrieval

CISA KEV, NVD, data.gov.in and World Bank are deliberately blocked from flattening into language-model text. They require structured source-specific readers, schema validators and retrieval-index manifests. Those are separate future modules.

## CLI commands

FineWeb-Edu local Parquet conversion (requires explicit ingestion approval and a verified local acquisition manifest):

```bash
python -m scripts.read_dataset \
  --dataset-id fineweb-edu \
  --input /path/to/approved-fineweb-shard.parquet \
  --manifest /path/to/acquisition-manifest.json \
  --output /path/to/fineweb.canonical.jsonl
```

Source conversion (requires completed ingestion approval plus a locally available, hash-matching acquisition manifest):

```bash
python -m scripts.read_dataset \
  --dataset-id uci-sms-spam \
  --input /path/to/SMSSpamCollection \
  --manifest /path/to/acquisition-manifest.json \
  --output /path/to/uci-sms-spam.canonical.jsonl
```

Canonical preparation (also checks the ingestion gate):

```bash
python -m scripts.prepare_dataset \
  --dataset-id uci-sms-spam \
  --purpose classification \
  --input /path/to/uci-sms-spam.canonical.jsonl \
  --output-dir /path/to/prepared/uci-sms-spam
```

## Important limitations

- No source reader downloads files or calls an API.
- IndicCorpV2, phishing CSV, OpenStax, Project Gutenberg and structured retrieval readers are not implemented.
- The Wikipedia reader emits raw wikitext, not rendered article prose.
- Unicode/script detection and quality filtering are not privacy safeguards.
- No current dataset has acquisition, ingestion or training approval. Do not run the real-data commands until the corresponding registry gates have been deliberately completed.
