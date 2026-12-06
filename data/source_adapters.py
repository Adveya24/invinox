"""Metadata-only adapter specifications for Invinox's 11 selected sources.

This module performs no network requests and reads no dataset files. It describes
source-specific schemas and provides safe, testable record validation/normalisation
for later, separately authorised ingestion code.
"""
from dataclasses import asdict, dataclass
from typing import Any
import json


@dataclass(frozen=True)
class SourceAdapter:
    dataset_id: str
    source_format: str
    system_role: str
    strategy: str
    pipeline_category: str
    text_fields: tuple[str, ...] = ()
    label_fields: tuple[str, ...] = ()
    id_fields: tuple[str, ...] = ()
    language_fields: tuple[str, ...] = ()
    required_any_groups: tuple[tuple[str, ...], ...] = ()
    pretraining_candidate: bool = False
    structured_retrieval_only: bool = False
    reader_implemented: bool = False
    privacy_hold: bool = False
    rights_hold: bool = False
    safety_notes: str = ""


ADAPTERS = {
    "fineweb-edu": SourceAdapter(
        dataset_id="fineweb-edu",
        source_format="Parquet",
        system_role="general_language_pretraining",
        pipeline_category="general_pretraining",
        strategy="Read only the exact approved Parquet shards; preserve URL, score, language and source metadata.",
        text_fields=("text",),
        id_fields=("id", "url"),
        language_fields=("language", "lang"),
        pretraining_candidate=True,
        reader_implemented=True,
        safety_notes="Web-crawled content. Apply quality, provenance, privacy and source-rights filters; do not treat educational score as factual verification.",
    ),
    "wikipedia-dumps": SourceAdapter(
        dataset_id="wikipedia-dumps",
        source_format="Wikimedia XML dump",
        system_role="encyclopaedic_pretraining_and_retrieval",
        pipeline_category="general_pretraining",
        strategy="Parse selected dated text dumps; exclude media by default; retain page/revision IDs and page URL; render wikitext via a separate verified AST stage before pretraining.",
        text_fields=("text", "revision_text", "wikitext"),
        id_fields=("page_id", "revision_id", "title"),
        language_fields=("language", "wiki_code"),
        pretraining_candidate=True,
        reader_implemented=True,
        safety_notes="Imported passages and individual media may have separate rights. Preserve attribution and revision provenance; do not flatten templates or references without a documented parser.",
    ),
    "indiccorp-v2": SourceAdapter(
        dataset_id="indiccorp-v2",
        source_format="Explicitly configured local txt_lines / txt_paragraphs / jsonl / parquet (pinned IndicCorpV2 split)",
        system_role="indic_language_pretraining",
        pipeline_category="general_pretraining",
        strategy="Select language/config splits explicitly and retain language identifiers; do not merge languages before language-balanced sampling.",
        text_fields=("text", "sentence"),
        id_fields=("id", "document_id"),
        language_fields=("language", "lang", "language_code"),
        pretraining_candidate=True,
        reader_implemented=True,
        safety_notes="Use IndicCorpV2 only. Verify the CC0 statement's scope and upstream provenance for every selected component before acquisition.",
    ),
    "uci-sms-spam": SourceAdapter(
        dataset_id="uci-sms-spam",
        source_format="TSV",
        system_role="sms_spam_classifier",
        pipeline_category="specialist_classification",
        strategy="Map the original label and message columns; preserve original class labels and create leakage-resistant stratified splits.",
        text_fields=("text", "sms", "message"),
        label_fields=("label", "category", "class"),
        id_fields=("id", "message_id"),
        required_any_groups=(("label", "category", "class"), ("text", "sms", "message")),
        reader_implemented=True,
        safety_notes="Small historical corpus. Preserve original attribution; group duplicates before splitting and do not treat it as representative of current Indian scams.",
    ),
    "phishing-email-curated": SourceAdapter(
        dataset_id="phishing-email-curated",
        source_format="CSV (11 source files in Zenodo v1)",
        system_role="email_phishing_classifier",
        pipeline_category="specialist_classification",
        strategy="Keep component-dataset identity; harmonise labels only with a documented mapping; group duplicates before train/validation/test splitting.",
        text_fields=("text", "body", "email", "message", "content"),
        label_fields=("label", "class", "category", "type"),
        id_fields=("id", "email_id", "message_id"),
        required_any_groups=(("label", "class", "category", "type"),),
        reader_implemented=False,
        privacy_hold=True,
        safety_notes="Disabled until a tested privacy detection/redaction pipeline exists. Licence unresolved across the aggregation. Inspect personal data, headers and signatures; store URLs inertly and never open malicious links during parsing.",
    ),
    "cisa-kev": SourceAdapter(
        dataset_id="cisa-kev",
        source_format="JSON/CSV catalogue",
        system_role="vulnerability_retrieval",
        pipeline_category="structured_retrieval",
        strategy="Index the dated KEV catalogue as structured records; keep CISA update date and canonical CVE identifier.",
        id_fields=("cveID", "cve_id"),
        required_any_groups=(("cveID", "cve_id"), ("shortDescription", "description"), ("dateAdded", "date_added")),
        structured_retrieval_only=True,
        reader_implemented=False,
        safety_notes="The catalogue is not a complete vulnerability list. Do not ingest linked third-party pages as though covered by the KEV data licence.",
    ),
    "nist-nvd": SourceAdapter(
        dataset_id="nist-nvd",
        source_format="NVD 2.0 JSON API/feed",
        system_role="vulnerability_retrieval",
        pipeline_category="structured_retrieval",
        strategy="Support both feed envelopes and individual CVE records; retain CVE ID, source timestamps, CVSS vector/version and references.",
        id_fields=("id", "cve_id"),
        required_any_groups=(("vulnerabilities", "cve"),),
        structured_retrieval_only=True,
        reader_implemented=False,
        safety_notes="Preserve lastModified and source attribution. Third-party references are not automatically part of the NVD dataset rights grant.",
    ),
    "data-gov-in": SourceAdapter(
        dataset_id="data-gov-in",
        source_format="Portal API / CSV / JSON (selected resource-specific schema)",
        system_role="india_public_data_retrieval",
        pipeline_category="structured_retrieval",
        strategy="Pin each dataset ID and resource ID; preserve publisher, update date, units, geography, licence and metadata.",
        id_fields=("dataset_id", "resource_id", "id"),
        required_any_groups=(("dataset_id", "resource_id", "id"),),
        structured_retrieval_only=True,
        reader_implemented=False,
        safety_notes="No portal-wide schema or licence assumption. Check GODL eligibility, privacy/sensitivity and terms for each selected resource.",
    ),
    "world-bank-open-data": SourceAdapter(
        dataset_id="world-bank-open-data",
        source_format="World Bank API / CSV / catalogue resource",
        system_role="economics_and_development_retrieval",
        pipeline_category="structured_retrieval",
        strategy="Store observations with country, indicator, period, value, unit, source note and retrieval timestamp.",
        id_fields=("indicator_id", "country_id", "dataset_id"),
        required_any_groups=(("indicator_id", "indicator", "dataset_id"),),
        structured_retrieval_only=True,
        reader_implemented=False,
        safety_notes="Each dataset may carry a different licence. Preserve indicator definitions, units, time periods and missing-value semantics.",
    ),
    "openstax": SourceAdapter(
        dataset_id="openstax",
        source_format="Publisher HTML/PDF textbook",
        system_role="educational_reference_candidate",
        pipeline_category="conditional_reference",
        strategy="Select exact title/edition/revision; extract chapters with book, chapter, attribution and embedded-content metadata.",
        text_fields=("text", "content", "chapter_text"),
        id_fields=("book_id", "chapter_id", "title"),
        pretraining_candidate=True,
        reader_implemented=False,
        rights_hold=True,
        safety_notes="CC BY-NC-SA 4.0 restricts commercial use absent permission. Adapter is metadata-only; do not acquire or process until written rights clearance.",
    ),
    "project-gutenberg": SourceAdapter(
        dataset_id="project-gutenberg",
        source_format="Per-ebook TXT/HTML/EPUB",
        system_role="literature_and_history_reference_candidate",
        pipeline_category="conditional_reference",
        strategy="Pin individual ebook IDs and release files; retain author, publication date, source licence text and India-specific rights decision.",
        text_fields=("text", "content"),
        id_fields=("ebook_id", "book_id", "title"),
        pretraining_candidate=True,
        reader_implemented=False,
        rights_hold=True,
        safety_notes="Check copyright in India per title. Do not bulk-download from the main site; respect Gutenberg terms and use an authorised mirror if later approved.",
    ),
}


def list_adapters() -> list[dict[str, Any]]:
    """Return serialisable adapter metadata; no source access occurs."""
    return [asdict(ADAPTERS[key]) for key in sorted(ADAPTERS)]


def get_adapter(dataset_id: str) -> SourceAdapter:
    try:
        return ADAPTERS[dataset_id]
    except KeyError as exc:
        raise KeyError(f"No source adapter registered for '{dataset_id}'") from exc


def _has_value(record: dict[str, Any], aliases: tuple[str, ...]) -> bool:
    return any(
        key in record and record[key] is not None and str(record[key]).strip() != ""
        for key in aliases
    )


def validate_source_record(dataset_id: str, record: Any) -> tuple[bool, list[str]]:
    """Validate a single already-provided record against its adapter contract."""
    adapter = get_adapter(dataset_id)
    errors: list[str] = []

    if not isinstance(record, dict):
        return False, ["record must be a JSON object"]

    for aliases in adapter.required_any_groups:
        if not _has_value(record, aliases):
            errors.append("missing one of required fields: " + " / ".join(aliases))

    if adapter.text_fields and not _has_value(record, adapter.text_fields):
        errors.append("missing non-empty text field: " + " / ".join(adapter.text_fields))

    if adapter.label_fields and not _has_value(record, adapter.label_fields):
        errors.append("missing label field: " + " / ".join(adapter.label_fields))

    return len(errors) == 0, errors


def normalize_text_record(
    dataset_id: str,
    record: dict[str, Any],
    source_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Convert an eligible text record to Invinox JSONL shape.

    This function deliberately refuses structured retrieval-only datasets.
    It does not approve rights, read files, download data, or write output.
    """
    adapter = get_adapter(dataset_id)
    if adapter.structured_retrieval_only:
        raise ValueError(
            f"{dataset_id} is a structured retrieval source; "
            "do not flatten it into pretraining text automatically"
        )

    valid, errors = validate_source_record(dataset_id, record)
    if not valid:
        raise ValueError("; ".join(errors))

    text_value = next(
        record[field] for field in adapter.text_fields
        if field in record and isinstance(record[field], str) and record[field].strip()
    )
    labels = {
        field: record[field]
        for field in adapter.label_fields
        if field in record and record[field] is not None
    }
    record_id = next(
        (record[field] for field in adapter.id_fields if record.get(field) not in (None, "")),
        None,
    )
    language = next(
        (record[field] for field in adapter.language_fields if record.get(field) not in (None, "")),
        None,
    )

    return {
        "text": text_value,
        "labels": labels,
        "source": {
            "dataset_id": dataset_id,
            "record_id": record_id,
            "language": language,
            "source_url": source_metadata.get("source_url"),
            "version": source_metadata.get("version"),
            "license_id": source_metadata.get("license_id"),
            "terms_url": source_metadata.get("terms_url"),
        },
    }


def canonical_json(record: dict[str, Any]) -> str:
    """Stable JSON representation for manifests/tests; not a dataset exporter."""
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
