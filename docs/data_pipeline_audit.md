# Invinox 11-Dataset Data Pipeline Audit

**Audit date:** 2026-12-06
**Registry state:** All 11 datasets remain `candidate`, `license_review_status: pending`, `acquisition_status: not_authorized`, `download_status: not_downloaded`, `ingestion_status: not_approved`, `training_status: not_approved`.
**Network & acquisition rule:** Zero real datasets downloaded, ingested, or approved.

## Classification Summary

| Category | Datasets |
|---|---|
| **General pretraining** | `fineweb-edu`, `wikipedia-dumps`, `indiccorp-v2` |
| **Specialist classification** | `uci-sms-spam`, `phishing-email-curated` *(privacy hold)* |
| **Structured retrieval / reference data** | `cisa-kev`, `nist-nvd`, `data-gov-in`, `world-bank-open-data` |
| **Conditional educational / literature reference** | `openstax` *(NC restriction hold)*, `project-gutenberg` *(India copyright hold)* |

Structured retrieval sources (`cisa-kev`, `nist-nvd`, `data-gov-in`, `world-bank-open-data`) are explicitly blocked from flattening into generic pretraining text (`structured_retrieval_only=True` in `data/source_adapters.py` and `data/preparation.py`).

---

## Per-Dataset Audit

### 1. `fineweb-edu` — FineWeb-Edu
- **Classification:** General pretraining (`general_pretraining`)
- **Expected file format:** Local Parquet shard files (`.parquet`)
- **Expected schema:** Required string column `text`; optional allowlisted columns `id`, `url`, `date`, `dump`, `language`, `language_score`, `score`, `token_count`. Non-allowlisted columns are never read.
- **Metadata retained:** `dataset_id`, `record_id`, `version`, `license_id`, `source_url` (document URL with catalog fallback), `catalog_source_url`, `terms_url`, `language`, `document_url`, `date`, `dump`, `language_score`, `educational_score` (metadata only, never factual verification), `token_count`.
- **Rights considerations:** Dataset card states ODC-By 1.0; underlying web pages come from Common Crawl and remain subject to third-party rights and Common Crawl Terms of Use. Requires legal review and exact Hub commit + shard manifest pinning.
- **Privacy and safety considerations:** Public web crawl may still contain PII or harmful text; quality filtering in `preparation.py` is not PII redaction.
- **Processing steps:** `scripts/read_dataset.py` (registry + SHA-256 manifest gate) → `iter_fineweb_edu_parquet` (batch-streamed PyArrow reader; skips null/empty text) → `write_canonical_jsonl` → `scripts/prepare_dataset.py` / `prepare_normalized_jsonl` (NFKC + whitespace, length ≥100, alphanumeric ratio ≥0.25, SQLite exact dedupe, 98/1/1 hash split).
- **Test coverage:** `tests/test_fineweb_reader.py` (10 tests covering mocked batches, allowlist, null/empty text, missing/non-string `text`, batching, real synthetic PyArrow Parquet, missing metadata columns, corrupt file, `preparation.py` integration, CLI approval gate) + `tests/test_source_adapters.py` + `tests/test_preparation.py`.
- **Current implementation status:** **Implemented & verified** (synthetic fixtures).

### 2. `wikipedia-dumps` — Wikimedia Wikipedia dumps
- **Classification:** General pretraining (`general_pretraining`; also usable for retrieval once indexed)
- **Expected file format:** Wikimedia pages-articles XML (`.xml`, `.xml.bz2`, `.xml.gz`), namespaced or unnamespaced, legacy or slot-based (`<slots><slot role="main">`).
- **Expected schema:** `<page>` with `<title>`, `<id>`, `<ns>`, optional `<redirect/>`, and `<revision>` containing `<id>`, optional `<model>`, and `<text>`.
- **Metadata retained:** `dataset_id`, `record_id` (`{page_id}:{revision_id}`), `version`, `license_id`, `source_url` (per-page URL), `catalog_source_url`, `terms_url`, `language`, `page_id`, `revision_id`, `page_title`, `page_namespace`, `content_model`, `text_state` (`raw_wikitext` → `rendered_plain_text`), `transformations_applied`, `renderer`.
- **Rights considerations:** CC BY-SA 4.0 and GFDL for community text; imported passages and media files carry separate licences. Share-alike obligations for model weights/outputs require legal review. Exclude media by default.
- **Privacy and safety considerations:** Skip non-main namespaces (Talk/User pages) and redirects by default; reject non-wikitext content models (`css`, `javascript`, `wikibase-item`), redirects, and broken/residual markup.
- **Processing steps:** `scripts/read_dataset.py` (registry + manifest gate) → `iter_wikipedia_xml` (emits `raw_wikitext`, rejected by `preparation.py`) → `scripts/render_wikipedia.py` / `render_wikipedia_jsonl` (`mwparserfromhell` AST renderer emitting `rendered_plain_text` only on validated success) → `prepare_normalized_jsonl` (pretraining dedupe & splits).
- **Test coverage:** `tests/test_raw_readers.py` (XML reader, slots, `.bz2`, options, CLI gate) + `tests/test_wikipedia_renderer.py` (English, Hindi, Marathi XML fixtures; conservative removal of templates/refs/tables/categories/media; malformed output rejection; raw-vs-rendered `preparation.py` integration; CLI gate) + `tests/test_preparation.py`.
- **Current implementation status:** **Implemented & verified** (XML reader + separate AST renderer; template/Lua expansion intentionally omitted as documented).

### 3. `indiccorp-v2` — AI4Bharat IndicCorpV2
- **Classification:** General pretraining (`general_pretraining`)
- **Expected file format:** Explicit schema configuration required (`txt_lines`, `txt_paragraphs` including `.gz`/`.bz2`, `jsonl`, or `parquet` per language split). Never guessed from file extension.
- **Expected schema:** Plain-text lines/paragraphs or structured `jsonl`/`parquet` with required `text` field (`text_field`), optional `id_field`, optional `language_field`. Pinned to IndicCorpV2 splits (e.g. `hin_Deva`, `mar_Deva`, `ben_Beng`, `tam_Taml`, etc.).
- **Metadata retained:** `dataset_id`, `release_series` (`"IndicCorpV2"`), `record_id`, `version`, `license_id`, `source_url`, `terms_url`, `language`, `source_split`, `source_format`.
- **Rights considerations:** Dataset card states CC0 for datasets created as part of the work; upstream web-derived text provenance and CC0 scope require maintainer confirmation before acquisition. Do not conflate IndicCorpV2 with older IndicCorp releases.
- **Privacy and safety considerations:** Languages are never silently merged; conflicting per-row language labels fail closed with `ValueError`. Preparation tracks `language_counts` separately from `script_counts` (since Devanagari covers Hindi, Marathi, Sanskrit, Nepali, etc.).
- **Processing steps:** `scripts/read_dataset.py` (registry + manifest gate, explicit `--indiccorp-format` and `--language`) → `iter_indiccorp_v2` (batch-streamed) → `write_canonical_jsonl` → `prepare_normalized_jsonl`.
- **Test coverage:** `tests/test_indiccorp_v2_reader.py` (Hindi, Marathi, Tamil, Bengali, Telugu, Urdu fixtures across `txt_lines`, `txt_paragraphs`, `jsonl`, `.gz`, `.bz2`, `parquet`; mixed-language/bad-format rejection; `preparation.py` integration; CLI gate) + `tests/test_source_adapters.py`.
- **Current implementation status:** **Implemented & verified** (synthetic fixtures).

### 4. `uci-sms-spam` — UCI SMS Spam Collection
- **Classification:** Specialist classification (`specialist_classification`)
- **Expected file format:** Tab-separated UTF-8 text file (`SMSSpamCollection`, two columns: label + message).
- **Expected schema:** `<label>\t<message>` per non-empty line; labels restricted to `ham` and `spam`; tabs inside message preserved.
- **Metadata retained:** `dataset_id`, `record_id` (`line:{line_number}`), `version`, `license_id`, `source_url`, `terms_url`, `language` (`en`), `labels` (`{"class": "ham"|"spam"}`).
- **Rights considerations:** CC BY 4.0 (DOI `10.24432/C5CC84`); preserve attribution to Almeida & Hidalgo.
- **Privacy and safety considerations:** Error messages never log message body; exact duplicates are deduplicated and conflicting labels are quarantined before stratified 80/10/10 splitting. Dated non-Indian corpus (baseline only, not representative of current Indian UPI/KYC SMS fraud).
- **Processing steps:** `scripts/read_dataset.py` (registry + manifest gate) → `iter_uci_sms_tsv` → `write_canonical_jsonl` → `prepare_normalized_jsonl` (`purpose="classification"`).
- **Test coverage:** `tests/test_raw_readers.py` + `tests/test_preparation.py` (including full `iter_uci_sms_tsv` → `prepare_normalized_jsonl` integration, conflict quarantine, and CLI gates) + `tests/test_source_adapters.py`.
- **Current implementation status:** **Implemented & verified** (synthetic fixtures).

### 5. `phishing-email-curated` — Phishing Email Curated Datasets (Zenodo v1)
- **Classification:** Specialist classification (`specialist_classification`) — **DISABLED (privacy hold)**
- **Expected file format:** 11 CSV files (`Zenodo v1`, DOI `10.5281/zenodo.8339691`).
- **Expected schema:** Expected email text/body fields (`text`/`body`/`email`/`message`/`content`), label field (`label`/`class`/`category`/`type`), optional ID, plus component-dataset origin identity.
- **Metadata retained (planned):** Component dataset ID, original/harmonised class label, inert URL representations, source version/MD5/SHA-256.
- **Rights considerations:** Zenodo record Rights section is unclear while NLM catalogue reports CC BY 4.0; source-by-source licence verification across all 11 component datasets (1995–2022) is unresolved.
- **Privacy and safety considerations:** Emails may contain personal names, email addresses, headers, signatures, and live phishing URLs. **Hard-blocked** in `data/preparation.py` (`PRIVACY_HOLD_DATASETS`) and `data/source_adapters.py` (`privacy_hold=True`) until a separate tested PII detection/redaction and inert-URL parser pipeline exists.
- **Processing steps (blocked):** Not enabled. Future work requires PII/header redaction, inert URL canonicalisation, label harmonisation table, and grouped duplicate splitting.
- **Test coverage:** `tests/test_source_adapters.py` (schema validation + `privacy_hold`), `tests/test_preparation.py` (`PermissionError` enforcement).
- **Current implementation status:** **Metadata-only & explicitly disabled** (missing CSV reader + missing PII redaction pipeline).

### 6. `cisa-kev` — CISA Known Exploited Vulnerabilities (KEV)
- **Classification:** Structured retrieval / reference data (`structured_retrieval`)
- **Expected file format:** JSON or CSV catalogue from `CISAgov/kev-data` pinned to an immutable Git commit.
- **Expected schema:** Required fields `cveID` / `cve_id`, `shortDescription` / `description`, `dateAdded` / `date_added`; plus vendor, product, vulnerabilityName, dueDate, requiredAction, knownRansomwareCampaignUse, notes.
- **Metadata retained (planned):** `cveID`, catalogue `catalogVersion`, `dateReleased`, `dateAdded`, `dueDate`, source commit SHA, licence (`CC0 1.0`).
- **Rights considerations:** KEV repository data is CC0 1.0; third-party linked advisories, CISA marks, and DHS seal are excluded.
- **Privacy and safety considerations:** Do not crawl/ingest linked third-party remediation pages; never flatten into pretraining prose; catalogue is not an exhaustive vulnerability inventory.
- **Processing steps (blocked from text pipeline):** Blocked by `structured_retrieval_only=True`. Structured reader `iter_cisa_kev_records` implemented in `data/retrieval_readers.py` (`scripts/read_retrieval.py`, gated by `require_ingestion_authorized` + `verify_manifest_for_input`); retrieval indexer remains future work.
- **Test coverage:** `tests/test_source_adapters.py` (schema validation + anti-flattening check) + `tests/test_retrieval_readers.py`.
- **Current implementation status:** **Structured retrieval reader implemented & verified (synthetic JSON/CSV fixtures); text flattening blocked**.

### 7. `nist-nvd` — NIST National Vulnerability Database (NVD)
- **Classification:** Structured retrieval / reference data (`structured_retrieval`)
- **Expected file format:** NVD 2.0 JSON API snapshots or dated JSON feeds paired with `.meta` checksum/timestamp files.
- **Expected schema:** NVD 2.0 feed envelope (`vulnerabilities`) or individual `cve` objects containing `id`, `published`, `lastModified`, `descriptions`, `metrics` (CVSS), `weaknesses`, `configurations`, `references`.
- **Metadata retained (planned):** `cve.id`, `sourceIdentifier`, `lastModified`, CVSS vectors/versions, reference URLs, feed `.meta` SHA-256.
- **Rights considerations:** Government database with third-party references/CPE/CWE enrichment; linked third-party references are not automatically covered by one grant.
- **Privacy and safety considerations:** Timestamped snapshots prevent stale vulnerability guidance; never flatten into pretraining text or fetch linked third-party URLs automatically.
- **Processing steps (blocked from text pipeline):** Blocked by `structured_retrieval_only=True` in both `source_adapters.py` and `preparation.py`. Structured reader `iter_nist_nvd_records` (with `.meta` SHA-256 verifier) implemented in `data/retrieval_readers.py` (`scripts/read_retrieval.py`); retrieval indexer remains future work.
- **Test coverage:** `tests/test_source_adapters.py` + `tests/test_preparation.py` (anti-flattening checks) + `tests/test_retrieval_readers.py`.
- **Current implementation status:** **Structured retrieval reader + `.meta` SHA-256 verifier implemented & verified (synthetic `.json.gz` + `.meta` fixtures); text flattening blocked**.

### 8. `data-gov-in` — Open Government Data Platform India
- **Classification:** Structured retrieval / reference data (`structured_retrieval`)
- **Expected file format:** Resource-specific CSV, JSON, or pinned portal API export per individually selected dataset/resource ID.
- **Expected schema:** Per-resource schema requiring an explicit `dataset_id`, `resource_id`, or `id`, plus publisher, revision date, units, geography, and licence metadata.
- **Metadata retained (planned):** `dataset_id`, `resource_id`, ministry/department publisher, revision/updated timestamp, geographic scope, units, GODL attribution/DOI/URI.
- **Rights considerations:** Government Open Data License - India (GODL) applies only to eligible, non-sensitive, shareable datasets; requires dataset-by-dataset licence and exclusion verification.
- **Privacy and safety considerations:** Reject datasets containing personal, sensitive, or restricted records; preserve units and time periods without flattening tables into ungrounded prose.
- **Processing steps (blocked from text pipeline):** Blocked by `structured_retrieval_only=True`. Resource-pinned reader `iter_data_gov_in_records` implemented in `data/retrieval_readers.py` (`scripts/read_retrieval.py`); retrieval indexer remains future work.
- **Test coverage:** `tests/test_source_adapters.py` (resource ID validation & `structured_retrieval` category) + `tests/test_retrieval_readers.py`.
- **Current implementation status:** **Structured retrieval reader implemented & verified (synthetic resource-pinned CSV/JSON fixtures); text flattening blocked**.

### 9. `world-bank-open-data` — World Bank Open Data
- **Classification:** Structured retrieval / reference data (`structured_retrieval`)
- **Expected file format:** World Bank API / CSV / catalogue export pinned by dataset ID, indicator ID, country/region, time range, and retrieval timestamp.
- **Expected schema:** Observation records requiring `indicator_id` / `indicator` / `dataset_id`, plus country, period, numeric/null value semantics, unit, and dataset licence.
- **Metadata retained (planned):** `dataset_id`, `indicator_id`, `country_id`, period, value, unit, indicator definition, dataset-specific licence (`CC BY 4.0` default or ODbL/exception), retrieval timestamp.
- **Rights considerations:** Default CC BY 4.0 for World Bank-produced open datasets, but third-party datasets carry other licences (including ODbL) that must be checked per dataset.
- **Privacy and safety considerations:** Preserve missing-value vs zero semantics, units, and observation dates; never flatten numeric series into unattributed pretraining prose.
- **Processing steps (blocked from text pipeline):** Blocked by `structured_retrieval_only=True`. Observation reader `iter_world_bank_records` (preserving zero vs missing values and units) implemented in `data/retrieval_readers.py` (`scripts/read_retrieval.py`); retrieval indexer remains future work.
- **Test coverage:** `tests/test_source_adapters.py` (indicator validation, `structured_retrieval_only` check) + `tests/test_retrieval_readers.py`.
- **Current implementation status:** **Structured retrieval reader implemented & verified (synthetic JSON/CSV fixtures); text flattening blocked**.

### 10. `openstax` — OpenStax Textbooks
- **Classification:** Conditional educational / literature reference (`conditional_reference`) — **RIGHTS HOLD**
- **Expected file format:** Publisher HTML/EPUB/PDF textbooks pinned by exact book ID, edition, and revision date.
- **Expected schema:** Chapter/section text (`text`/`content`/`chapter_text`) with `book_id`, `chapter_id`, `title`, edition, and embedded-content attribution.
- **Metadata retained (planned):** Book title, edition, revision, chapter ID, author/OpenStax attribution, embedded third-party media exclusions.
- **Rights considerations:** **CC BY-NC-SA 4.0** prohibits commercial use absent written permission. Because Invinox is intended as a reusable model/product, training/ingestion remains blocked (`rights_hold=True`) until written commercial permission or a strictly non-commercial separation decision is documented.
- **Privacy and safety considerations:** Exclude embedded third-party figures/materials not covered by OpenStax's licence; preserve educational citation metadata.
- **Processing steps:** Metadata-only; no reader implemented until rights clearance.
- **Test coverage:** `tests/test_source_adapters.py` (`rights_hold=True`, `conditional_reference` category).
- **Current implementation status:** **Metadata-only & on rights hold** (no reader implemented).

### 11. `project-gutenberg` — Project Gutenberg Selected Ebooks
- **Classification:** Conditional educational / literature reference (`conditional_reference`) — **RIGHTS HOLD**
- **Expected file format:** Per-ebook plain text (`.txt`), HTML, or EPUB fetched only from an approved mirror if later authorised (never bulk-scraped from the main site).
- **Expected schema:** Text content (`text`/`content`) with `ebook_id`, `book_id`, `title`, author, publication/death dates, in-book licence text, and India copyright determination.
- **Metadata retained (planned):** `ebook_id`, release/edition date, author, publication year, India copyright clearance record, stripped Gutenberg header/footer metadata.
- **Rights considerations:** US public-domain status does **not** guarantee public-domain status under Indian copyright law; requires per-title India territorial copyright verification and compliance with Project Gutenberg trademark and automated-download mirror rules (`rights_hold=True`).
- **Privacy and safety considerations:** Strip Project Gutenberg boilerplate headers/footers cleanly when/if per-title readers are implemented; never imply Project Gutenberg endorsement.
- **Processing steps:** Metadata-only; no reader implemented until per-title Indian copyright clearance.
- **Test coverage:** `tests/test_source_adapters.py` (`rights_hold=True`, `conditional_reference` category).
- **Current implementation status:** **Metadata-only & on rights hold** (no reader implemented).
