# Privacy and Safety Pipeline

**Modules:** `data/privacy/` (`detectors.py`, `urls.py`, `pipeline.py`), `scripts/scan_privacy.py`, `tests/test_privacy.py`

## Pipeline Stages

1. **Active Content & URL Safety (`data/privacy/urls.py`):**
   - Strips `<script>` blocks, `javascript:`/`vbscript:`/`data:text/html` URIs, and inline `on*=` event handlers.
   - Detects URL shorteners (`bit.ly`, `tinyurl.com`, `t.co`, etc.), IP-literal URLs, userinfo URLs, and phishing keywords; defangs suspicious URLs (`hxxps://`, `[.]`) without ever fetching URLs.
2. **Contextual PII & Secret Detection (`data/privacy/detectors.py`):**
   - Pluggable `PrivacyDetector` interface (`CompositePrivacyDetector`, `RegexContextualPrivacyDetector`).
   - Detects emails, Indian/international phone numbers, Aadhaar-like numbers (Verhoeff checksum + context), PAN (`[A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z]`), IFSC (contextual), bank accounts (contextual), payment cards (Luhn checksum + context), IPv4 addresses (excluding version strings), API keys/private keys/Bearer tokens, and private URLs with auth query parameters.
3. **Deterministic Redaction & Audit (`data/privacy/pipeline.py`):**
   - Replaces matched spans with typed markers (`[REDACTED_EMAIL]`, `[REDACTED_PHONE]`, `[REDACTED_GOV_ID]`, `[REDACTED_FINANCIAL_ID]`, `[REDACTED_CARD]`, `[REDACTED_IP]`, `[REDACTED_SECRET]`, `[REDACTED_PRIVATE_URL]`).
   - Audit JSONL logs finding counts, categories, and reasons only — **never raw sensitive values**.
4. **Quarantine Thresholds:**
   - Quarantines documents containing secrets, stripped active scripts, `>= 2` high-severity PII findings, or `>= 5` total findings (configurable via `PrivacyConfig`).

## Commands & Failure Modes

```bash
python3 -m scripts.scan_privacy --dataset-id fineweb-edu --input in.jsonl --output out.jsonl --quarantine quar.jsonl --audit aud.jsonl
python3 -m unittest discover -s tests -p "test_privacy.py" -v
```

- **Failure mode:** Unapproved registry datasets raise `PermissionError` before reading input.
- **Limitation:** Regex + checksum scanning is a baseline guardrail, not complete PII protection; attach stronger local NER models via `PrivacyDetector` before processing high-risk corpora (`phishing-email-curated` remains hard-disabled).
