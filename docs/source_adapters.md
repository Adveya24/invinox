# Invinox source adapters

**Status:** First offline raw readers implemented for UCI SMS TSV and Wikimedia pages-articles XML. Other sources remain metadata-only.  
**Network behaviour:** Readers do not make HTTP requests, call APIs, download files, or access GCS.

## Run the tests

```bash
python -m unittest discover -s tests -p "test_source_adapters.py" -v
python -m unittest discover -s tests -p "test_raw_readers.py" -v
python -m unittest discover -s tests -p "test_acquisition_manifest.py" -v
```

## Adapter roles

- Base-text candidates: FineWeb-Edu, selected Wikipedia text, IndicCorpV2, conditionally OpenStax and Project Gutenberg.
- Specialist classifiers: UCI SMS Spam and the Phishing Email aggregation.
- Structured retrieval only: CISA KEV, NVD, data.gov.in and World Bank.

Structured records are deliberately not flattened into generic pretraining text. Their values, units, identifiers and dates should stay structured and source-attributed in a retrieval index.

## Implemented local readers

### UCI SMS Spam

`data/raw_readers.py::iter_uci_sms_tsv` reads the original tab-separated layout. It splits only on the first tab so tabs inside a message remain part of the message. Labels are restricted to `ham` and `spam`. Each canonical record retains the immutable source version, licence, attribution URL and source line number.

### Wikimedia XML

`data/raw_readers.py::iter_wikipedia_xml` streams namespaced or unnamespaced pages-articles XML, including `.bz2` and `.gz` files. It selects the latest revision, supports both legacy revision text and slot-based main content, and by default excludes non-main namespaces and redirects.

The reader retains **raw wikitext** and tags it `text_state: raw_wikitext`. It does not expand templates, render references, remove markup, parse categories, or claim that wikitext is already clean prose. The preparation engine rejects this state as not training-ready until a separate tested renderer emits plain text. Page and revision IDs, page title, namespace, language, content model, source version and licence metadata are retained.

## Approval-gated CLI

The command-line entry point checks `require_ingestion_authorized()` before opening the input or manifest. It then verifies the local acquisition manifest against the SHA-256 stored in the registry and verifies the exact input file by basename, byte size and SHA-256.

Manifest schema v1:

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

Example after the dataset has independently passed rights, acquisition and ingestion approval and the manifest is available locally:

```bash
python -m scripts.read_dataset \
  --dataset-id uci-sms-spam \
  --input /path/to/SMSSpamCollection \
  --manifest /path/to/acquisition-manifest.json \
  --output /path/to/uci-sms-spam.canonical.jsonl
```

For a Wikipedia edition:

```bash
python -m scripts.read_dataset \
  --dataset-id wikipedia-dumps \
  --wiki-code enwiki \
  --input /path/to/enwiki-pages-articles.xml.bz2 \
  --manifest /path/to/acquisition-manifest.json \
  --output /path/to/wikipedia-en.canonical.jsonl
```

These examples are documentation only. They do not authorize acquisition or ingestion. The CLI writes canonical JSONL only; a separate approval-gated preparation step is still required.

## Deferred readers and safeguards

- FineWeb-Edu Parquet and IndicCorpV2 readers need exact pinned shard/config schemas and fixture coverage.
- **Phishing CSV is deliberately not enabled.** The current pipeline has no verified PII detection/redaction. Do not parse or prepare that corpus until a privacy-screening stage is implemented and tested.
- CISA KEV, NVD, data.gov.in and World Bank remain structured retrieval sources, not generic text readers.
- OpenStax and Project Gutenberg require exact title/edition or per-work rights decisions before any reader is enabled.

No adapter or parser grants rights, acquisition, ingestion or training approval.
