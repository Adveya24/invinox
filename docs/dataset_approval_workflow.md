# Dataset approval workflow — operator guide

This workflow intentionally does not download or import datasets. Each transition records evidence and requires a separate decision.

## Pull the latest repository changes

From the Invinox repository root in Colab:

```bash
git status --short
git pull --ff-only origin main
python -m scripts.datasets list
```

If `git status --short` shows local changes, stop and inspect them before pulling; do not discard them blindly.

## Workflow

### 1. Inspect a candidate

```bash
python -m scripts.datasets show --id fineweb-edu
```

### 2. Record a rights-review decision

Use `cleared` only after the exact licence, terms, source provenance, commercial-use status and restrictions have been reviewed. Record an evidence URL and a useful note.

```bash
python -m scripts.datasets rights-review \
  --id fineweb-edu \
  --decision pending \
  --evidence-url "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu" \
  --note "Pending legal review of ODC-By and underlying Common Crawl page rights."
```

Allowed decisions are `pending`, `cleared` and `blocked`. A recorded `cleared` value is a project decision, not legal advice.

### 3. Pin exact source version and files

Use an immutable release, commit hash, DOI version or dated snapshot. Do not use moving references such as `main`, `master` or `latest`.

```bash
python -m scripts.datasets pin-source \
  --id fineweb-edu \
  --version "v1.4.0 plus immutable Hugging Face commit SHA" \
  --files "sample/10BT exact Parquet shard list"
```

This records metadata only. It performs no network request.

### 4. Authorise acquisition

Only after rights review is cleared and an exact source pin is recorded:

```bash
python -m scripts.datasets authorize-acquisition \
  --id fineweb-edu \
  --confirm "AUTHORIZE ACQUISITION fineweb-edu"
```

This only records authorisation. It does not download files.

### 5. Record completed acquisition

After a separately authorised download, create a manifest containing exact filenames, sizes, publisher checksums and locally computed SHA-256 hashes. Then record its location and SHA-256:

```bash
python -m scripts.datasets mark-acquired \
  --id fineweb-edu \
  --manifest-uri "gs://YOUR_BUCKET/acquisition-manifests/fineweb-edu.json" \
  --manifest-sha256 "64-character-hex-SHA256"
```

The command does not itself verify or download the files. The manifest must be independently audited before recording it.

### 6. Authorise ingestion

```bash
python -m scripts.datasets authorize-ingestion \
  --id fineweb-edu \
  --confirm "AUTHORIZE INGESTION fineweb-edu"
```

### 7. Record processed data and quality audit

After processing has actually completed, record the processed manifest hash and quality report:

```bash
python -m scripts.datasets mark-ingested \
  --id fineweb-edu \
  --processed-manifest-sha256 "64-character-hex-SHA256" \
  --audit-note "Record count, filters, deduplication, split policy, contamination and privacy checks."
```

### 8. Separately authorise training

```bash
python -m scripts.datasets authorize-training \
  --id fineweb-edu \
  --note "Approved for the specified Invinox training run after rights and data-quality review." \
  --confirm "AUTHORIZE TRAINING fineweb-edu"
```

### 9. Verify and export training-ready datasets

```bash
python -m scripts.datasets check-approved --id fineweb-edu
python -m scripts.datasets export-approved
```

The exporter includes only datasets that pass every gate. The training loader must call `require_approved_dataset` before opening any dataset files.

## Safety properties

- All eleven current records remain candidates.
- Existing records default to no acquisition authorisation.
- Rights clearance alone does not authorise acquisition.
- Acquisition does not authorise ingestion.
- Ingestion does not authorise training.
- Exact source pins and SHA-256 manifests are required.
- This CLI has no download command and never contacts dataset providers.
