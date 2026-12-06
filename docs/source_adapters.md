# Invinox source adapters

**Status:** Offline raw readers implemented for FineWeb-Edu Parquet shards, AI4Bharat IndicCorpV2 (`txt_lines`, `txt_paragraphs`, `jsonl`, `parquet`), UCI SMS TSV, and Wikimedia pages-articles XML, plus a separate AST-based Wikipedia renderer (`data/wikipedia_renderer.py`). Other sources remain metadata-only.  
**Network behaviour:** Readers and renderers do not make HTTP requests, call APIs, download files, or access GCS.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

## Adapter roles

- **General pretraining:** `fineweb-edu`, `wikipedia-dumps` (after verified AST rendering), `indiccorp-v2` (language-isolated).
- **Specialist classification:** `uci-sms-spam`, `phishing-email-curated` (currently disabled on privacy hold).
- **Structured retrieval / reference data:** `cisa-kev`, `nist-nvd`, `data-gov-in`, `world-bank-open-data`.
- **Conditional educational / literature reference:** `openstax` (non-commercial restriction hold), `project-gutenberg` (per-title India copyright hold).

Structured records are deliberately not flattened into generic pretraining text. Their values, units, identifiers and dates should stay structured and source-attributed in a retrieval index.

## Implemented local readers and transformers

### FineWeb-Edu Parquet

`data/raw_readers.py::iter_fineweb_edu_parquet` streams one already-local Parquet shard with PyArrow's `ParquetFile.iter_batches`. It requires a string-compatible `text` column, skips null/empty/whitespace-only rows (preserving `row:{index}` numbering for subsequent rows), and reads only an allowlist of optional metadata columns: `id`, `url`, `date`, `dump`, `language`, `language_score`, `score` and `token_count`. Blank optional strings fall back cleanly (e.g. blank document URL falls back to `catalog_source_url`), and complex container payloads in metadata columns are omitted rather than serialised. The educational score is metadata only and is not a factuality check.

Install the optional reader dependency when exercising real Parquet shards:

```bash
python -m pip install -r requirements-parquet.txt
```

### AI4Bharat IndicCorpV2

`data/raw_readers.py::iter_indiccorp_v2` streams local IndicCorpV2 files using an explicit `IndicCorpV2SchemaConfig` rather than guessing file formats or languages from filenames. Supported explicit formats are `txt_lines`, `txt_paragraphs` (plus `.gz`/`.bz2`), `jsonl`, and `parquet`. Every record preserves:
- `dataset_id: "indiccorp-v2"` and `release_series: "IndicCorpV2"` (not conflated with older IndicCorp releases);
- canonical ISO language identifier (`language`) and IndicCorpV2 split tag (`source_split`, e.g. `hin_Deva`, `mar_Deva`, `tam_Taml`);
- explicit `record_id` (from `id_field` when configured, otherwise deterministic `{language}:{kind}:{index}`).

If a per-row `language_field` is configured and disagrees with the selected split language, the reader raises `ValueError` so languages are never silently merged.

### UCI SMS Spam

`data/raw_readers.py::iter_uci_sms_tsv` reads the original tab-separated layout. It splits only on the first tab so tabs inside a message remain part of the message. Labels are restricted to `ham` and `spam`. Each canonical record retains the immutable source version, licence, attribution URL and source line number.

### Wikimedia XML and AST text rendering

`data/raw_readers.py::iter_wikipedia_xml` streams namespaced or unnamespaced pages-articles XML, including `.bz2` and `.gz` files. It selects the latest revision, supports both legacy revision text and slot-based main content, and by default excludes non-main namespaces and redirects. It retains **raw wikitext** and tags it `text_state: "raw_wikitext"`.

`data/wikipedia_renderer.py` implements a separate, conservative transformation stage using `mwparserfromhell` (`requirements-wikipedia.txt`):
- Preserves `page_title`, `page_id`, `revision_id`, `language`, `page_namespace`, `content_model`, `source_url`, `version`, `license_id`, and `terms_url`.
- Renders headings, paragraphs, lists, bold/italic tags, ordinary wikilinks (`[[target|display]]`, `[[target]]`), external link labels, and HTML entities.
- Conservatively drops comments, templates, template arguments, `<ref>`/`<references>`, tables (`{|...|}` / `<table>`), `<gallery>`, `<math>`, magic words, and category/media/interwiki namespace links (including Hindi and Marathi namespaces).
- Records `transformations_applied` and `renderer` in `source` metadata.
- Rejects redirects, non-wikitext content models, empty/too-short output, infobox parameter debris, low-alphanumeric remnants, and residual markup (`{{`, `}}`, `[[`, `]]`, `{|`, `|}`, `<ref`, `<!--`).
- Sets `text_state: "rendered_plain_text"` **only** when rendering and post-render validation succeed.

**Documented parser limitations:**
1. Templates and Lua/Scribunto modules (such as `{{convert}}`, `{{cite ...}}`, infoboxes, navboxes, and inline language/transliteration templates) are dropped rather than expanded or guessed; prose residing solely inside template arguments is omitted rather than fabricated.
2. Tables are dropped rather than flattened into unstructured sentences.
3. `<math>` and `<gallery>` blocks are omitted to avoid emitting raw LaTeX or gallery syntax.
4. Language-specific namespace exclusions currently cover English, Hindi, and Marathi Wikimedia namespaces plus standard two-/three-letter interwiki codes; additional editions should extend `NON_PROSE_NAMESPACES` before ingestion.

Install the optional renderer dependency:

```bash
python -m pip install -r requirements-wikipedia.txt
```

## Approval-gated CLI

`scripts/read_dataset.py` and `scripts/render_wikipedia.py` check `require_ingestion_authorized()` before opening input files or manifests. `scripts/read_dataset.py` also verifies the local acquisition manifest SHA-256 against the registry and verifies the exact input file by basename, byte size and SHA-256.

Examples (documentation only — no dataset is currently authorised):

```bash
python -m scripts.read_dataset \
  --dataset-id fineweb-edu \
  --input /path/to/approved-fineweb-shard.parquet \
  --manifest /path/to/acquisition-manifest.json \
  --output /path/to/fineweb.canonical.jsonl

python -m scripts.read_dataset \
  --dataset-id indiccorp-v2 \
  --indiccorp-format parquet \
  --language hin_Deva \
  --input /path/to/hin_Deva-00000.parquet \
  --manifest /path/to/acquisition-manifest.json \
  --output /path/to/indiccorp-v2-hi.canonical.jsonl

python -m scripts.read_dataset \
  --dataset-id wikipedia-dumps \
  --wiki-code hiwiki \
  --input /path/to/hiwiki-pages-articles.xml.bz2 \
  --manifest /path/to/acquisition-manifest.json \
  --output /path/to/wikipedia-hi.raw.jsonl

python -m scripts.render_wikipedia \
  --input /path/to/wikipedia-hi.raw.jsonl \
  --output /path/to/wikipedia-hi.rendered.jsonl
```

## Deferred readers and safeguards

- **Phishing CSV is deliberately disabled.** `data/preparation.py` and `data/source_adapters.py` enforce a privacy hold until a separately implemented and tested PII detection/redaction stage exists.
- CISA KEV, NVD, data.gov.in and World Bank remain structured retrieval sources, not generic text readers.
- OpenStax and Project Gutenberg remain on rights hold pending written commercial permission (OpenStax) or per-title Indian copyright clearance (Project Gutenberg).
- See [data_pipeline_audit.md](file:///content/invinox/docs/data_pipeline_audit.md) for the complete 11-dataset audit matrix.
