# Invinox data preparation engine (v1)

**Status:** Offline canonical-record preparation engine plus local readers for FineWeb-Edu Parquet, IndicCorpV2, UCI SMS TSV and Wikimedia XML, and a separate AST-based Wikipedia renderer.  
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

## Implemented source readers and transformers

- **FineWeb-Edu Parquet** (`iter_fineweb_edu_parquet`): local, batch-streamed reader using PyArrow (`requirements-parquet.txt`). Validates a string-compatible `text` column, skips null/empty text rows, reads only allowlisted provenance/quality fields, normalises blank optional strings, and retains the educational score as metadata only.
- **AI4Bharat IndicCorpV2** (`iter_indiccorp_v2`): batch-streamed reader supporting explicit `IndicCorpV2SchemaConfig` configurations (`txt_lines`, `txt_paragraphs`, `jsonl`, `parquet`). Preserves per-record language identifiers, split tags (`hin_Deva`, `mar_Deva`, etc.), `release_series: "IndicCorpV2"`, and document IDs; fails closed on format omission or language mismatch.
- **UCI SMS Spam** (`iter_uci_sms_tsv`): source-specific TSV reader; validates `ham`/`spam`, preserves tabs inside the message body and emits classifier labels.
- **Wikimedia pages-articles XML** (`iter_wikipedia_xml`): streaming reader for XML, XML.BZ2 and XML.GZ; latest revision only; main namespace and non-redirect pages by default; raw wikitext is retained and explicitly tagged `text_state: "raw_wikitext"`.
- **Wikipedia AST text renderer** (`data/wikipedia_renderer.py`, `scripts/render_wikipedia.py`): separate `mwparserfromhell`-based stage (`requirements-wikipedia.txt`) that transforms `raw_wikitext` records into `rendered_plain_text` records while preserving page/revision/licence provenance, recording `transformations_applied`, and rejecting redirects, non-wikitext models, residual markup, or malformed output.

The ingestion CLI (`scripts/read_dataset.py`), Wikipedia renderer CLI (`scripts/render_wikipedia.py`), and preparation CLI (`scripts/prepare_dataset.py`) all refuse to proceed unless the dataset has passed `require_ingestion_authorized()` in `configs/dataset_registry.json`, and `scripts/read_dataset.py` additionally verifies the exact local source file against a SHA-256-pinned acquisition manifest.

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
- Rejects `wikipedia-dumps` records unless `source.text_state == "rendered_plain_text"` (never accepts `raw_wikitext` or unverified states).
- Blocks `phishing-email-curated` with a fail-closed `PermissionError` until a privacy detection/redaction pipeline exists.
- Normalises Unicode (NFKC) and whitespace conservatively.
- Applies basic length, alphanumeric-ratio and repeated-character quality checks.
- Calculates exact text SHA-256 and deduplicates using SQLite.
- Quarantines exact duplicate text with conflicting classification labels by excluding that digest from output.
- Adds Unicode script hints (`language_script`). These are NOT language identification; e.g. Devanagari may represent Hindi, Marathi, Sanskrit or other languages.
- Preserves and summarises `language_counts` from `source.language` separately from script hints.
- Writes deterministic train/validation/test splits.
- Writes a preparation manifest (`preparation_manifest.json`) with input/output SHA-256, counts, script distribution, language distribution, rejection reasons and source version.
- Does not include rejected source text in logs or reports.

## Pipeline modes

### Pretraining

Configured text candidates only: FineWeb-Edu, Wikipedia (rendered), IndicCorpV2, OpenStax and Project Gutenberg. Labels are rejected. Default minimum length is 100 characters. Hash-based deterministic split is 98% training, 1% validation, 1% test.

### Classification

Currently only UCI SMS Spam and Phishing Email Curated Datasets (the latter disabled on privacy hold). Labels are mandatory. Default minimum text length is one character. Deduplication occurs before a deterministic per-label 80/10/10 split; very small labels may have no validation sample.

**Privacy hold:** The Phishing Email corpus must not be processed until a separate privacy-screening and redaction stage has been implemented and verified.

### Structured retrieval

CISA KEV, NVD, data.gov.in and World Bank are deliberately blocked from flattening into language-model text. They require structured source-specific readers, schema validators and retrieval-index manifests.

## Important limitations

- No source reader downloads files or calls an API.
- Phishing CSV, OpenStax, Project Gutenberg and structured retrieval readers (CISA KEV, NVD, data.gov.in, World Bank) are not implemented.
- Wikipedia template expansion and table rendering are intentionally omitted; conservative omission avoids corrupting prose with template code or navigation debris.
- Unicode/script detection and quality filtering are not privacy safeguards.
- No current dataset has acquisition, ingestion or training approval.
