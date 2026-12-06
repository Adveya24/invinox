# Invinox dataset rights and acquisition review

**Review date:** 2026-12-06  
**Purpose:** Source-level due diligence before any acquisition decision.  
**Scope:** All 11 user-selected candidates.  
**Status:** Research only. No source data has been downloaded, copied, imported, or authorised for ingestion/training.

## Decision rule

A dataset remains `candidate` until the user separately authorises acquisition. Even after acquisition, it must pass a separate ingestion and training approval. A licence label on a hosting page is not legal advice or proof that every underlying record is clear.

## Review summary

| Dataset | Source/version candidate | Publicly visible size | Rights finding | Next gate |
|---|---|---:|---|---|
| FineWeb-Edu | Hugging Face `HuggingFaceFW/fineweb-edu`, v1.4.0, `sample/10BT` | About 28.5 GB for the 10BT sample configuration; 14 Parquet shards listed | ODC-By 1.0 is the dataset-card licence; Common Crawl terms also apply, and the individual crawled pages can remain subject to their own rights | Legal review of database licence, Common Crawl terms and underlying page rights; pin full Hub commit and all shard hashes |
| Wikipedia dumps | Dated XML dump per language edition | No single size; depends on wiki, dump date and file type | Community text is generally CC BY-SA 4.0 and GFDL, but imported passages may be CC BY-SA only or carry extra attribution; media has separate licences | Legal review of share-alike and model-weight implications; select exact language editions and dated dumps |
| AI4Bharat IndicCorpV2 | Hugging Face `ai4bharat/IndicCorpV2` | Viewer reports ~481M rows and 23 splits; total byte size not established from the card | Card says datasets created as part of the work are CC0; confirm scope for each included corpus/file and underlying source rights | Ask authors/maintainers to clarify source-content rights; pin commit and language files |
| UCI SMS Spam Collection | DOI `10.24432/C5CC84` | 5,574 messages; repository page reports 198.6 KB | CC BY 4.0 | Record attribution/citation; review personal-data exposure and leakage-safe evaluation split |
| Phishing Email Curated Datasets | Zenodo DOI `10.5281/zenodo.8339691`, v1 (2023-09-13) | 449.3 MB, 11 CSV files | Zenodo's displayed Rights/License section does not specify a clear licence in the retrieved record; an external catalogue reports CC BY 4.0, which is not enough to clear all 11 source datasets | Obtain depositor clarification and rights for each component; privacy and malicious-URL handling review |
| CISA KEV | CISA canonical catalogue; CISAGov `kev-data` mirror | Compact, changes over time; exact bytes at snapshot time not pinned | Mirror repository explicitly says KEV data is CC0 1.0; third-party links, CISA marks and DHS seal are not included in that grant | Pin exact Git commit and JSON/CSV/schema hashes; preserve update timestamps; don't ingest linked pages as KEV data |
| NIST NVD | NVD 2.0 APIs and feeds | Variable. NVD page's sample table lists 2026 CVE feed ~40.59 MB and 2025 ~24.49 MB at its displayed snapshot; live values change | Government database with third-party references/content caveats; avoid blanket assumptions for every embedded or linked item | Use API/feeds and META; preserve source field, modified date and SHA-256; legal review of third-party content |
| data.gov.in | Individual portal dataset IDs and resource revisions | No portal-wide size or version | GODL permits reuse of shareable, non-sensitive public-funded data, with attribution and conditions; not every portal record is automatically cleared | Select records individually; verify dataset metadata, sensitivity, exclusion and licence |
| World Bank Open Data | Individual catalogue dataset and indicator versions | No single corpus size | CC BY 4.0 is default for World Bank-produced open datasets; catalogue also labels other licences including ODbL and exceptions | Select only dataset entries explicitly carrying a compatible licence; preserve attribution, units, dates and changes |
| OpenStax | Exact textbook title, edition and revision | Varies by book | CC BY-NC-SA 4.0; noncommercial restriction and share-alike obligations; commercial permission request route exists | Keep on hold for commercial Invinox unless written permission is obtained and reviewed |
| Project Gutenberg | Individual ebook IDs and release versions; do not treat library as one corpus | Varies per title | Work-specific rights; US public-domain status is not a guarantee for India. Project Gutenberg also has trademark terms and prohibits automated bulk use of the main site; use mirrors for bulk downloads if later authorised | Check each title under Indian copyright law, embedded licence and trademark conditions; use approved mirror only |

## Exact versions and checksums

No complete acquisition version has been locked yet. The following are source selectors, not final immutable pins:

1. **FineWeb-Edu:** `v1.4.0` + `sample/10BT`. The current dataset page reports 28.5 GB and lists 14 Parquet shard files. At acquisition, record the full Hugging Face commit hash (not a moving `main` reference), exact shard paths, byte lengths and publisher-provided integrity metadata where available. Compute SHA-256 for every downloaded shard. Do not re-use a checksum copied from a different FineWeb version.
2. **Wikipedia:** Select an exact dated dump separately for each chosen language edition and content type. Record dump date, wiki project, filename and the official checksum manifest if supplied; calculate SHA-256 locally as well.
3. **IndicCorpV2:** Pin the Hugging Face repository commit and exact language/configuration directories. The card exposes 23 splits and a ~481M-row viewer count, but this is not a complete byte-size manifest. Resolve rights scope before acquisition.
4. **UCI SMS Spam:** Pin DOI `10.24432/C5CC84` and the exact UCI archive version. The repository lists a 198.6 KB download. No publisher SHA-256 was confirmed in this review; compute SHA-256 on the acquired original archive.
5. **Phishing Email:** Pin DOI `10.5281/zenodo.8339691`, version v1. Zenodo lists MD5 values for all 11 files. MD5 is retained only as publisher-listed transfer metadata; compute SHA-256 locally. The listed files total 449.3 MB. The rights field must be resolved before acquisition.
6. **CISA KEV:** Pin an immutable commit SHA in `CISAGov/kev-data` and exact JSON, CSV and schema files. The repository is updated whenever CISA updates the catalogue, so a branch name is not a reproducible version.
7. **NVD:** Prefer NVD 2.0 API for incremental current retrieval or date-stamped JSON feeds for archival snapshots. Use feed-specific `.meta` files: NVD documents that metadata includes last-modified time, compressed/uncompressed sizes and SHA-256 of uncompressed data. Capture META and feed in the same acquisition transaction.
8. **data.gov.in:** No global version exists. Pin one dataset ID, resource ID, revision/update date and exact API/resource URL per selected dataset. Capture metadata response and source file hash.
9. **World Bank:** Pin catalogue dataset ID, indicator code, country/region, period, version (where exposed), query parameters and retrieval timestamp. Do not treat an API response without the query parameters/date as a reproducible snapshot.
10. **OpenStax:** Pin book identifier, edition, revision date, individual chapters/assets and embedded attributions. Rights permission must be resolved first.
11. **Project Gutenberg:** Pin individual ebook ID, release/version date, file format, in-book licence text and author/publication data used for the India copyright review. Do not use the Gutenberg home site for automated bulk access; its terms direct bulk downloaders to mirrors.

### Published integrity metadata observed

- **Phishing Email v1:** Zenodo lists MD5 values for all 11 files (for example, `CEAS_08.csv` MD5 `1f0d59191eec892a709995d48cd8decb`). The complete file manifest is on the record page. These MD5s are not SHA-256.
- **NVD 2.0 feeds:** the publisher documents a `.meta` file containing `lastModifiedDate`, uncompressed size, compressed sizes and SHA-256 for each feed.
- **FineWeb-Edu, Wikimedia, IndicCorpV2, UCI, CISA, data.gov.in, World Bank, OpenStax and Gutenberg:** this review does not establish a complete current publisher SHA-256 manifest for the exact future subset. Do not invent one. Capture publisher hashes if available and calculate independent SHA-256 on every acquired file.

## Rights details and unresolved questions

### FineWeb-Edu
The Hugging Face dataset page labels the data ODC-By. FineWeb-Edu is filtered from Common Crawl. Common Crawl's terms state crawled content may have separate terms from the original content owners and disclaim guarantees about accuracy, lawfulness or non-infringement. Therefore ODC-By for the dataset/database is not proof that every underlying webpage is relicensed for commercial model training. Obtain legal advice on the interaction of ODC-By, Common Crawl terms and source-page copyright. Consider exclusion of pages without a defensible rights basis if the intended use requires it.

### Wikipedia
Wikimedia Terms of Use state contributor-authored text is generally licensed under CC BY-SA 4.0 and GFDL, but imported text can carry a compatible CC BY-SA licence without GFDL and can have additional attribution. The page history, footer and discussion should be reviewed for imported text. The share-alike implications for downstream corpora, model weights and distribution are a legal question; do not mark clear based only on a generic Wikipedia licence label. Use text-only dumps unless media receives a separate rights review.

### IndicCorpV2
The dataset card says: "All the datasets created as part of this work will be released under a CC-0 license." The card also describes web-derived monolingual corpora. The remaining question is whether CC0 clearly covers each distributed row/file and what rights the corpus creators had in each upstream source. Obtain a written clarification from AI4Bharat or use only components for which provenance and rights can be demonstrated. Do not confuse IndicCorpV2 with older IndicCorp distributions.

### UCI SMS Spam
The repository explicitly states CC BY 4.0. Preserve attribution to Tiago Almeida and José Hidalgo and the DOI. Review whether any message contains personal information and implement deduplication/grouped train-test splitting. The collection is dated and should be considered an initial baseline, not a current India-focused scam corpus.

### Phishing Email
Zenodo says the release contains 11 datasets spanning 1995–2022, with 449.3 MB in 11 CSVs. The displayed record's Rights section does not identify an unambiguous licence. A different catalogue's CC BY 4.0 metadata must not be treated as proof that every component has that licence. Request a rights statement and a source-by-source licence/permission table from the depositor. Also review privacy, email addresses, signatures, headers, personal data and how URLs are stored. Never open embedded URLs while parsing the corpus.

### CISA KEV
The CISAGov data repository explicitly states that its KEV data is CC0 1.0. It also warns that third-party links inside the catalogue remain subject to third-party policies/licences and that the CISA logo/DHS seal are not granted. Treat the JSON/CSV catalogue as the candidate data, not every linked remediation page.

### NVD
NVD offers 2.0 APIs and JSON feeds; its documentation prefers APIs for updates and explains that META files expose timestamps, sizes and SHA-256. NVD contains third-party references and data may be enriched from external sources. Store source and reference URLs, preserve update timestamps, and do not copy linked third-party content into the corpus without a separate rights review.

### data.gov.in
GODL applies to shareable, non-sensitive information generated using public funds by Government of India agencies, subject to conditions. It provides worldwide, royalty-free, non-exclusive permission for covered data and requires attribution including provider, source and DOI/URL/URI. This is not a blanket licence for every record or every government website. Select only explicitly eligible catalogue entries and check privacy/sensitivity and any exclusions.

### World Bank
World Bank's catalogue identifies CC BY 4.0 as the default for datasets produced by the World Bank and released as open data, but states that many datasets have other licences and are labelled accordingly. The catalogue also describes ODbL cases. Read the licence field for every selected dataset and retain attribution, changes, units, definitions and date ranges.

### OpenStax
OpenStax explicitly identifies CC BY-NC-SA 4.0 and says content may not be used commercially without permission. Since Invinox is intended as a reusable model/product, do not include this material in the commercial training corpus unless written permission is granted. Keep the candidate in the project inventory but mark its training use blocked pending permission.

### Project Gutenberg
Project Gutenberg says non-US users must check their own country's copyright law and that it gives no assurance about status outside the US. Some titles are still copyrighted; permissions for such works may not extend to downstream users. The site also says automated bulk downloaders should use a mirror rather than the main website, and its trademark has separate terms for commercial use. Select individual titles only after India-specific review; don't use "Project Gutenberg" branding in a way that implies endorsement.

## Cost / storage estimate (not a quote)

No downloads or cloud operations have been run and no acquisition bill has been incurred. Most listed catalogues and public repositories do not charge a dataset licence fee for eligible use, but this does not mean every transfer, API request or reuse is free.

For the existing Mumbai Cloud Storage bucket, the public Cloud Storage pricing table displays a regional Standard storage rate of $0.000027397 per GiB-hour (about $0.02 per GiB for a 730-hour month, before currency conversion and SKU/account-specific adjustments). Indicative storage-only illustrations:
- 50 GiB retained: about $1.00/month.
- 100 GiB retained: about $2.00/month.
- 500 GiB retained: about $10.00/month.

These are rough list-price illustrations, not a quote for the user's billing account. Confirm the asia-south1 SKU in the Google Cloud calculator before any upload. Storage is only one component: API operations, network egress, CPU processing, temporary working files and GPU training are separate. Ingress into Cloud Storage is generally not charged, but source-provider transfer conditions and any later egress still require checking.

The FineWeb-Edu 10BT sample alone is about 28.5 GB; UCI SMS about 198.6 KB; the Zenodo phishing aggregation 449.3 MB. The other source collections have no single fixed size until an exact snapshot or dataset subset is chosen. The 100M–300M token pilot is a target corpus size, not a guarantee that only that many source bytes need to be read; subset selection must be reproducible.

## Recommended sequence

1. Complete written rights clarification for IndicCorpV2 and the phishing aggregation.
2. Have a qualified reviewer assess FineWeb/Common Crawl and Wikipedia share-alike/model-weight implications.
3. Resolve which exact eligible data.gov.in and World Bank catalogue entries to select.
4. Select exact titles for Gutenberg and request OpenStax commercial permission if desired.
5. Only after rights checks, pin immutable versions and final file manifests for all 11.
6. Present the acquisition list and exact projected storage/network costs to the user for explicit approval.
7. Download only the specifically approved versions/subsets; calculate SHA-256 and write an acquisition manifest.
8. Obtain a separate user decision before ingestion and another before training.

## Official references reviewed

- FineWeb-Edu dataset card and v1.4.0 sample: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- Common Crawl Terms of Use: https://www.commoncrawl.org/terms-of-use
- Wikimedia Terms of Use: https://foundation.wikimedia.org/wiki/Terms_of_Use
- IndicCorpV2: https://huggingface.co/datasets/ai4bharat/IndicCorpV2
- UCI SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Phishing Email Curated Datasets v1: https://zenodo.org/records/8339691
- CISA KEV data mirror and licence: https://github.com/CISAgov/kev-data
- NVD feeds and META documentation: https://nvd.nist.gov/vuln/data-feeds
- Government Open Data License India: https://data.gov.in/Godl
- World Bank public licences: https://datacatalog.worldbank.org/public-licenses
- OpenStax licensing: https://help.openstax.org/s/article/Licensing-information-of-OpenStax-textbooks
- Project Gutenberg terms and permissions: https://www.gutenberg.org/policy/terms_of_use and https://www.gutenberg.org/policy/permission.html
- Google Cloud Storage pricing: https://cloud.google.com/storage/pricing

**Current result:** 11 candidates remain in the registry. All remain `candidate`; licence review status remains `pending`; download, ingestion and training statuses remain unapproved.
