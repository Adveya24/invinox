# Invinox: 11-dataset integration plan

**Status:** Candidate architecture / further due diligence only  
**Date:** 2026-12-06  
**Repository:** `Adveya24/invinox`

## Non-negotiable status

All eleven user-selected datasets are represented in `configs/dataset_registry.json` as `candidate`. Every entry has:
- `license_review_status: pending`
- `download_status: not_downloaded`
- `ingestion_status: not_approved`
- `training_status: not_approved`

This document authorises no download, import, preprocessing, ingestion or training. A candidate is not a legal clearance or a training approval.

## Why all eleven belong, but not all in the same pipeline

"In Invinox" does not mean every source should be concatenated into the base-model text stream. Different sources provide different forms of value. Structured security catalogues and changing government/economic indicators are more useful as timestamped retrieval sources; labelled spam/phishing examples are specialist classifier data; books and encyclopaedia text may contribute to pretraining only after rights review.

| # | Candidate | Intended Invinox role | First subset / treatment | Main gate |
|---|---|---|---|---|
| 1 | FineWeb-Edu | General-language base pretraining | Start by evaluating a 10B-token source sample; initially benchmark only 100M–300M cleaned tokens | ODC-By attribution plus underlying Common Crawl/source-rights review |
| 2 | Wikipedia dumps | Encyclopaedic knowledge, history and retrieval; possible pretraining | Selected dated text dumps and selected language editions; initially 20M–50M tokens after dedupe | CC BY-SA/GFDL implications, imported text and attribution/legal analysis |
| 3 | AI4Bharat IndicCorpV2 | Indian-language pretraining | Pin V2 release/commit; start with balanced Marathi, Hindi and other chosen Indic-language subsets | V2 card states CC0 for datasets created as part of the work; verify scope and upstream provenance. Do not conflate with older IndicCorp releases |
| 4 | UCI SMS Spam | SMS spam/scam specialist classifier and evaluation | All 5,574 labelled examples; stratified, leakage-resistant split | CC BY 4.0 attribution and source citation |
| 5 | Phishing Email Curated Datasets | Email phishing specialist classifier | First inspect schema/labels; then a 10k–30k reviewed-example pilot if permitted | Zenodo record rights metadata is unclear; NLM catalogue reports CC BY 4.0. Confirm with depositor and all 11 source collections; privacy review |
| 6 | CISA KEV | Cybersecurity retrieval and vulnerability intelligence | Full current catalogue snapshot plus update stream; keep each dated snapshot | KEV data repository states CC0; linked third-party resources remain separately licensed |
| 7 | NIST NVD | CVE/vulnerability retrieval and explanation | Dated NVD 2.0 API/feed snapshots, prioritised by time/product/topic | Field/source provenance, third-party references, feed metadata and NIST terms |
| 8 | data.gov.in | Indian government/statistical retrieval | Select 20–50 individually reviewed dataset IDs; retain revision dates | GODL applies to eligible shareable datasets; check each dataset's own licence and sensitivity |
| 9 | World Bank Open Data | Economics/business/statistical retrieval | Select 50–100 indicators with country, unit, time range and version | CC BY 4.0 is default for World Bank-produced open datasets; exceptions for third-party data |
| 10 | OpenStax | Education/reference candidate | Hold at zero training tokens until written permission or a clearly non-commercial use decision is documented | CC BY-NC-SA 4.0 restricts commercial use; third-party content may differ |
| 11 | Project Gutenberg | Selective literature/history reference and possible pretraining | 10–20 individually cleared ebook IDs, not a bulk mirror | Verify each title's copyright status in India, not merely US status; respect Gutenberg terms/trademark |

Subset quantities above are planning targets, not acquired data or approved budgets. The initial token pilot is designed to validate the data pipeline and learning behaviour, not to constitute full 3B pretraining.

## System layout

### A. Base-model pretraining
Candidate text sources, after clearance:
- FineWeb-Edu: general educational web prose.
- Wikipedia: encyclopaedic and historical prose.
- IndicCorpV2: Indian-language coverage.
- Project Gutenberg: selected, individually cleared books.
- OpenStax: only if separate permission or legally compatible use is confirmed.

These sources need common normalisation, language identification, exact deduplication, near-deduplication, contamination checks, quality filtering, tokenizer conversion and train/validation/test partitioning. Preserve per-document source and rights metadata through every stage.

### B. Specialist scam/security models
- UCI SMS Spam: SMS spam baseline and evaluation.
- Phishing Email: email classifier only after component-rights and privacy review.
- A later Indian fraud dataset phase should cover UPI, KYC, courier, job/internship, investment and impersonation fraud; that is outside this eleven-source candidate set.

Use separate train/validation/test splits and group near-duplicate messages together before splitting to avoid leakage. Keep malicious URLs inert; never open them during dataset processing. Strip or protect personal data.

### C. Dynamic reference and retrieval system
- CISA KEV and NVD: vulnerability search and dated snapshots.
- data.gov.in: Indian public datasets.
- World Bank: economic/development indicators.
- Wikipedia, OpenStax and Gutenberg may provide reference texts only when their reuse terms permit the intended access and product mode.

Every retrieved record should carry publisher, canonical URL, source version or retrieval timestamp, licence identifier, and relevant dates. Do not train changing facts into the base model as a substitute for live updates.

## Version and checksum policy

Do not use moving branch names such as `main`, `master`, `latest`, or a live API response as a reproducible version on its own.

For every future acquisition, record:
1. Publisher, canonical source URL, dataset/release ID and terms URL.
2. Immutable commit, DOI/version, dated dump, feed snapshot or dataset revision.
3. Exact selected file paths and byte sizes.
4. Publisher-provided checksums and checksum algorithm, where available.
5. Independently computed SHA-256 of every acquired file.
6. Acquisition timestamp, tool/version, and any API parameters.
7. Raw-to-cleaned transformation manifest, output hashes, filtering rules and record counts.

A publisher MD5 is useful for checking transfer consistency but SHA-256 should be computed for Invinox's own manifest. If the publisher provides no checksum, the local SHA-256 proves the identity of the retained copy after acquisition, not publisher authenticity.

Current candidate pin strategies:
- FineWeb-Edu: dataset release v1.4.0; exact Hub commit and shard list still to pin. The `sample-10BT` config is a proposed source subset, not a frozen file manifest.
- Wikipedia: exact dated dump per language edition, then manifest/checksum file.
- IndicCorpV2: exact Hugging Face repository commit and selected language files; version/commit still to pin.
- UCI SMS Spam: DOI 10.24432/C5CC84 and original archive; calculate SHA-256 upon authorised retrieval.
- Phishing Email: Zenodo DOI 10.5281/zenodo.8339691, version v1; retain the 11 component files and their published MD5 values, then calculate SHA-256.
- CISA KEV: exact CISAGov repository commit and JSON/CSV/schema file hashes.
- NVD: exact NVD 2.0 feed/API query parameters and dated feed META/checksum records.
- data.gov.in: exact dataset IDs, revisions and API/resource URLs.
- World Bank: exact dataset/indicator IDs, version where available, country/time filters and access timestamp.
- OpenStax: exact textbook, edition, revision and chapter files.
- Project Gutenberg: exact ebook IDs, release dates and file paths.

## Cost controls

No acquisition costs or storage costs have been incurred by this plan. Public access does not guarantee that every transfer, API, egress operation or reuse is free. Before acquisition, create a per-dataset estimate including:
- selected compressed download size;
- expected expanded raw size;
- cleaned text and tokenised shard size;
- duplicate copies/backups and retained versions;
- GCS Mumbai Standard storage and operations;
- network egress if data leaves Google Cloud;
- CPU time for cleaning/deduplication/tokenisation;
- GPU cost for downstream training.

Do not buy/provision training GPUs or start a large-scale data transfer based only on these candidate estimates.

## Release gate

A dataset may progress only through these explicit states:

`candidate` → `rights_review` → `approved_for_acquisition` → `acquired_and_hashed` → `approved_for_ingestion` → `processed_and_audited` → `approved_for_training`

The current repository registry's `status: approved` is the training gate. No entry is approved. The licence review must be recorded, and a separate user decision is required before acquisition, ingestion and training. Do not mark a licence as cleared merely because a dataset card has a licence label; record restrictions, exceptions and unresolved questions.

## Immediate engineering work, with no dataset transfer

1. Keep all 11 rows in the registry as candidates.
2. Complete rights review and exact version pinning one source at a time.
3. Build source adapters and metadata validators without fetching dataset payloads.
4. Build the common preprocessing interface and synthetic fixture tests.
5. Add specialist classification interfaces for SMS and phishing independently of the language-model pretraining loader.
6. Implement retrieval adapters for KEV, NVD, data.gov.in and World Bank, initially against schema fixtures or documented API metadata rather than importing source data.
7. Add hard gates so the trainer only reads a generated approved-dataset manifest.

## Primary references

- FineWeb-Edu: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- Wikimedia dumps and reuse: https://dumps.wikimedia.org/ and https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use
- IndicCorpV2: https://huggingface.co/datasets/ai4bharat/IndicCorpV2
- UCI SMS Spam: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Phishing Email Curated Datasets: https://zenodo.org/records/8339691
- CISA KEV data mirror and licence: https://github.com/CISAgov/kev-data
- NVD feeds: https://nvd.nist.gov/vuln/data-feeds
- India GODL: https://data.gov.in/Godl
- World Bank licences: https://datacatalog.worldbank.org/public-licenses
- OpenStax licence: https://help.openstax.org/s/article/Licensing-information-of-OpenStax-textbooks
- Project Gutenberg terms: https://www.gutenberg.org/policy/terms_of_use

**Bottom line:** all eleven are part of the Invinox plan. They are assigned to the correct system component; none has been downloaded, imported, or authorised for training.
