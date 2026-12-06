"""Offline raw-source readers for Invinox dataset files.

Readers only parse files already present on local storage. They never download,
fetch, or approve datasets. Use scripts/read_dataset.py for the registry-gated
command-line entry point.
"""
from __future__ import annotations

import bz2
from dataclasses import dataclass
import gzip
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable, Iterator
from urllib.parse import quote


def _required_metadata(source_metadata: dict[str, Any]) -> dict[str, str]:
    if not isinstance(source_metadata, dict):
        raise TypeError("source_metadata must be a dictionary")
    required = ("version", "license_id")
    missing = [key for key in required if not str(source_metadata.get(key, "")).strip()]
    if missing:
        raise ValueError("Missing source metadata: " + ", ".join(missing))
    return {
        "version": str(source_metadata["version"]).strip(),
        "license_id": str(source_metadata["license_id"]).strip(),
        "source_url": str(source_metadata.get("source_url") or "").strip(),
        "terms_url": str(source_metadata.get("terms_url") or "").strip(),
    }


def _validate_batch_size(batch_size: int) -> int:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    return batch_size


def iter_uci_sms_tsv(
    path: str | Path,
    source_metadata: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """Read the original UCI SMS Spam Collection tab-separated text file."""
    metadata = _required_metadata(source_metadata)
    source_path = Path(path)
    with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = line.rstrip("\r\n")
            if "\t" not in row:
                raise ValueError(f"Malformed UCI SMS row at line {line_number}: expected a tab separator")
            raw_label, message = row.split("\t", 1)
            label = raw_label.strip().casefold()
            if label not in {"ham", "spam"}:
                raise ValueError(f"Unsupported UCI SMS label at line {line_number}: {raw_label.strip()!r}")
            if not message.strip():
                raise ValueError(f"Empty UCI SMS message at line {line_number}")

            source = {
                "dataset_id": "uci-sms-spam",
                "record_id": f"line:{line_number}",
                "version": metadata["version"],
                "license_id": metadata["license_id"],
                "source_url": metadata["source_url"],
                "terms_url": metadata["terms_url"],
                "language": "en",
            }
            yield {"text": message, "labels": {"class": label}, "source": source}


def _load_pyarrow_parquet():
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError(
            "Parquet reading requires PyArrow. Install it with "
            "python -m pip install -r requirements-parquet.txt."
        ) from exc
    return parquet


def _validate_arrow_string_column(schema_arrow: Any, column_name: str, dataset_label: str) -> None:
    """Validate that a real PyArrow schema field for text has a string-compatible type."""
    if not hasattr(schema_arrow, "field"):
        return
    try:
        import pyarrow as pa
    except ImportError:
        return

    field_type = schema_arrow.field(column_name).type
    if pa.types.is_dictionary(field_type):
        field_type = field_type.value_type

    is_string_view = hasattr(pa.types, "is_string_view") and pa.types.is_string_view(field_type)
    if not (
        pa.types.is_string(field_type)
        or pa.types.is_large_string(field_type)
        or is_string_view
        or pa.types.is_null(field_type)
    ):
        raise ValueError(
            f"{dataset_label} column '{column_name}' must have a string Arrow type, found {field_type}"
        )


def _json_scalar(value: Any) -> Any:
    """Keep supported metadata JSON-safe without serialising complex payloads."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (dict, list, tuple, set, bytes, bytearray)):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _clean_optional_str(value: Any) -> str | None:
    scalar = _json_scalar(value)
    if scalar is None:
        return None
    text = str(scalar).strip()
    return text if text else None


def iter_fineweb_edu_parquet(
    path: str | Path,
    source_metadata: dict[str, Any],
    *,
    batch_size: int = 1024,
) -> Iterator[dict[str, Any]]:
    """Stream FineWeb-Edu text rows from one already-local Parquet shard.

    Only the text column and a small allowlist of provenance/quality metadata
    columns are read. Educational score is preserved as metadata, not treated
    as factual verification. No file discovery, downloads or network access occur.
    """
    metadata = _required_metadata(source_metadata)
    batch_size = _validate_batch_size(batch_size)

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    parquet = _load_pyarrow_parquet()
    parquet_file = parquet.ParquetFile(source_path)
    available = set(parquet_file.schema_arrow.names)
    if "text" not in available:
        raise ValueError("FineWeb-Edu Parquet shard is missing required 'text' column")
    _validate_arrow_string_column(parquet_file.schema_arrow, "text", "FineWeb-Edu")

    optional_columns = (
        "id",
        "url",
        "date",
        "dump",
        "language",
        "language_score",
        "score",
        "token_count",
    )
    selected_columns = ["text"] + [
        name for name in optional_columns if name in available
    ]

    row_number = 0
    for batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=selected_columns,
        use_threads=True,
    ):
        for row in batch.to_pylist():
            current_row = row_number
            row_number += 1
            text_value = row.get("text")
            if text_value is None:
                continue
            if not isinstance(text_value, str):
                raise ValueError(
                    f"FineWeb-Edu text value at row {current_row} is not a string"
                )
            if not text_value.strip():
                continue

            record_id = _clean_optional_str(row.get("id")) or f"row:{current_row}"
            document_url = _clean_optional_str(row.get("url"))
            language = _clean_optional_str(row.get("language"))
            source = {
                "dataset_id": "fineweb-edu",
                "record_id": record_id,
                "version": metadata["version"],
                "license_id": metadata["license_id"],
                "source_url": document_url or metadata["source_url"],
                "catalog_source_url": metadata["source_url"],
                "terms_url": metadata["terms_url"],
                "language": language,
                "document_url": document_url,
                "date": _json_scalar(row.get("date")),
                "dump": _clean_optional_str(row.get("dump")),
                "language_score": _json_scalar(row.get("language_score")),
                "educational_score": _json_scalar(row.get("score")),
                "token_count": _json_scalar(row.get("token_count")),
            }
            yield {"text": text_value, "labels": {}, "source": source}


# Explicit AI4Bharat IndicCorpV2 language/split registry (not older IndicCorp).
# Verified against upstream ai4bharat/IndicCorpV2 README configs (23 splits) plus data/en.txt.
# Maps documented Hugging Face split identifiers and ISO language codes to (iso_code, upstream_split).
INDICCORP_V2_LANGUAGES: dict[str, tuple[str, str]] = {
    "asm_beng": ("as", "asm_Beng"),
    "as": ("as", "asm_Beng"),
    "ben_beng": ("bn", "ben_Beng"),
    "bn": ("bn", "ben_Beng"),
    "brx_deva": ("brx", "brx_Deva"),
    "brx": ("brx", "brx_Deva"),
    "doi_deva": ("doi", "doi_Deva"),
    "doi": ("doi", "doi_Deva"),
    "en": ("en", "en"),
    "gom_deva": ("gom", "gom_Deva"),
    "gom": ("gom", "gom_Deva"),
    "guj_gujr": ("gu", "guj_Gujr"),
    "gu": ("gu", "guj_Gujr"),
    "hin_deva": ("hi", "hin_Deva"),
    "hi": ("hi", "hin_Deva"),
    "kan_knda": ("kn", "kan_Knda"),
    "kn": ("kn", "kan_Knda"),
    "kas_arab": ("ks", "kas_Arab"),
    "ks": ("ks", "kas_Arab"),
    "khasi": ("kha", "khasi"),
    "kha": ("kha", "khasi"),
    "mai_deva": ("mai", "mai_Deva"),
    "mai": ("mai", "mai_Deva"),
    "mal_mlym": ("ml", "mal_Mlym"),
    "ml": ("ml", "mal_Mlym"),
    "mar_deva": ("mr", "mar_Deva"),
    "mr": ("mr", "mar_Deva"),
    "mni_mtei": ("mni", "mni_Mtei"),
    "mni": ("mni", "mni_Mtei"),
    "npi_deva": ("ne", "npi_Deva"),
    "ne": ("ne", "npi_Deva"),
    "ory_orya": ("or", "ory_Orya"),
    "or": ("or", "ory_Orya"),
    "pan_guru": ("pa", "pan_Guru"),
    "pa": ("pa", "pan_Guru"),
    "san_deva": ("sa", "san_Deva"),
    "sa": ("sa", "san_Deva"),
    "santhali": ("sat", "santhali"),
    "sat": ("sat", "santhali"),
    "snd_deva": ("sd", "snd_Deva"),
    "sd": ("sd", "snd_Deva"),
    "tam_taml": ("ta", "tam_Taml"),
    "ta": ("ta", "tam_Taml"),
    "tel_telu": ("te", "tel_Telu"),
    "te": ("te", "tel_Telu"),
    "urd_arab": ("ur", "urd_Arab"),
    "ur": ("ur", "urd_Arab"),
}

INDICCORP_V2_FORMATS = ("txt_lines", "txt_paragraphs", "jsonl", "parquet")


@dataclass(frozen=True)
class IndicCorpV2SchemaConfig:
    """Explicit schema configuration for reading local AI4Bharat IndicCorpV2 files."""

    source_format: str
    language: str
    split_name: str | None = None
    text_field: str = "text"
    id_field: str | None = None
    language_field: str | None = None
    batch_size: int = 1024


def resolve_indiccorp_v2_language(value: str) -> tuple[str, str]:
    """Resolve an IndicCorpV2 ISO code or Hugging Face split tag to (language, split)."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("IndicCorpV2 language must be a non-empty string")
    key = value.strip().lower()
    if key not in INDICCORP_V2_LANGUAGES:
        raise ValueError(
            f"Unsupported IndicCorpV2 language/split {value!r}; "
            "provide a documented IndicCorpV2 ISO code or split tag (e.g. 'hi', 'hin_Deva', 'mr', 'mar_Deva')"
        )
    return INDICCORP_V2_LANGUAGES[key]


def _open_text_stream(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="strict")
    if suffix == ".bz2":
        return bz2.open(path, "rt", encoding="utf-8", errors="strict")
    return path.open("r", encoding="utf-8", errors="strict")


def _iter_line_batches(handle: Iterable[str], batch_size: int) -> Iterator[list[tuple[int, str]]]:
    batch: list[tuple[int, str]] = []
    for line_number, line in enumerate(handle, start=1):
        batch.append((line_number, line))
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _iter_paragraph_batches(handle: Iterable[str], batch_size: int) -> Iterator[list[tuple[int, str]]]:
    batch: list[tuple[int, str]] = []
    current_lines: list[str] = []
    doc_index = 0

    for raw_line in handle:
        stripped = raw_line.rstrip("\r\n")
        if stripped.strip() == "":
            if current_lines:
                doc_index += 1
                batch.append((doc_index, "\n".join(current_lines)))
                current_lines = []
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
        else:
            current_lines.append(stripped)

    if current_lines:
        doc_index += 1
        batch.append((doc_index, "\n".join(current_lines)))
    if batch:
        yield batch


def _indiccorp_record(
    *,
    text: str,
    record_id: str,
    language: str,
    source_split: str,
    source_format: str,
    metadata: dict[str, str],
) -> dict[str, Any]:
    return {
        "text": text,
        "labels": {},
        "source": {
            "dataset_id": "indiccorp-v2",
            "release_series": "IndicCorpV2",
            "record_id": record_id,
            "version": metadata["version"],
            "license_id": metadata["license_id"],
            "source_url": metadata["source_url"],
            "terms_url": metadata["terms_url"],
            "language": language,
            "source_split": source_split,
            "source_format": source_format,
        },
    }


def iter_indiccorp_v2(
    path: str | Path,
    source_metadata: dict[str, Any],
    schema_config: IndicCorpV2SchemaConfig,
) -> Iterator[dict[str, Any]]:
    """Stream local AI4Bharat IndicCorpV2 files using an explicit schema configuration.

    The file format and language are never guessed from filenames. Every record
    retains its language identifier, split metadata, and release series marker
    ('IndicCorpV2') so languages are never merged anonymously and IndicCorpV2 is
    not conflated with older IndicCorp releases.
    """
    metadata = _required_metadata(source_metadata)
    if not isinstance(schema_config, IndicCorpV2SchemaConfig):
        raise TypeError("schema_config must be an IndicCorpV2SchemaConfig")

    source_format = schema_config.source_format
    if source_format not in INDICCORP_V2_FORMATS:
        raise ValueError(
            f"Unsupported IndicCorpV2 source_format {source_format!r}; "
            f"expected one of {', '.join(INDICCORP_V2_FORMATS)}"
        )

    batch_size = _validate_batch_size(schema_config.batch_size)
    language, default_split = resolve_indiccorp_v2_language(schema_config.language)
    source_split = default_split
    if schema_config.split_name is not None:
        split_lang, canonical_split = resolve_indiccorp_v2_language(schema_config.split_name)
        if split_lang != language:
            raise ValueError(
                f"IndicCorpV2 split_name {schema_config.split_name!r} conflicts with language {schema_config.language!r}"
            )
        source_split = canonical_split

    text_field = (schema_config.text_field or "").strip()
    if source_format in {"jsonl", "parquet"} and not text_field:
        raise ValueError("text_field must be a non-empty field name for jsonl/parquet")

    id_field = schema_config.id_field.strip() if schema_config.id_field else None
    language_field = schema_config.language_field.strip() if schema_config.language_field else None

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    if source_format == "txt_lines":
        with _open_text_stream(source_path) as handle:
            for batch in _iter_line_batches(handle, batch_size):
                for line_number, raw_line in batch:
                    text = raw_line.rstrip("\r\n")
                    if not text.strip():
                        continue
                    yield _indiccorp_record(
                        text=text,
                        record_id=f"{language}:line:{line_number}",
                        language=language,
                        source_split=source_split,
                        source_format=source_format,
                        metadata=metadata,
                    )
        return

    if source_format == "txt_paragraphs":
        with _open_text_stream(source_path) as handle:
            for batch in _iter_paragraph_batches(handle, batch_size):
                for doc_index, text in batch:
                    if not text.strip():
                        continue
                    yield _indiccorp_record(
                        text=text,
                        record_id=f"{language}:doc:{doc_index}",
                        language=language,
                        source_split=source_split,
                        source_format=source_format,
                        metadata=metadata,
                    )
        return

    if source_format == "jsonl":
        with _open_text_stream(source_path) as handle:
            for batch in _iter_line_batches(handle, batch_size):
                for line_number, raw_line in batch:
                    if not raw_line.strip():
                        continue
                    try:
                        row = json.loads(raw_line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Malformed IndicCorpV2 JSONL at line {line_number}"
                        ) from exc
                    if not isinstance(row, dict):
                        raise ValueError(
                            f"IndicCorpV2 JSONL row at line {line_number} must be a JSON object"
                        )
                    if text_field not in row:
                        raise ValueError(
                            f"IndicCorpV2 JSONL row at line {line_number} is missing '{text_field}'"
                        )
                    text_value = row.get(text_field)
                    if text_value is None:
                        continue
                    if not isinstance(text_value, str):
                        raise ValueError(
                            f"IndicCorpV2 '{text_field}' at line {line_number} is not a string"
                        )
                    if not text_value.strip():
                        continue

                    if language_field and row.get(language_field) not in (None, ""):
                        row_lang, _ = resolve_indiccorp_v2_language(str(row[language_field]))
                        if row_lang != language:
                            raise ValueError(
                                f"IndicCorpV2 row language {row[language_field]!r} at line {line_number} "
                                f"does not match configured language {language!r}"
                            )

                    raw_id = row.get(id_field) if id_field else None
                    record_id = _clean_optional_str(raw_id) or f"{language}:line:{line_number}"
                    yield _indiccorp_record(
                        text=text_value,
                        record_id=record_id,
                        language=language,
                        source_split=source_split,
                        source_format=source_format,
                        metadata=metadata,
                    )
        return

    # source_format == "parquet"
    parquet = _load_pyarrow_parquet()
    parquet_file = parquet.ParquetFile(source_path)
    available = set(parquet_file.schema_arrow.names)
    if text_field not in available:
        raise ValueError(
            f"IndicCorpV2 Parquet shard is missing required '{text_field}' column"
        )
    _validate_arrow_string_column(parquet_file.schema_arrow, text_field, "IndicCorpV2")

    selected_columns = [text_field]
    if id_field and id_field in available and id_field not in selected_columns:
        selected_columns.append(id_field)
    if language_field and language_field in available and language_field not in selected_columns:
        selected_columns.append(language_field)

    row_number = 0
    for batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=selected_columns,
        use_threads=True,
    ):
        for row in batch.to_pylist():
            current_row = row_number
            row_number += 1
            text_value = row.get(text_field)
            if text_value is None:
                continue
            if not isinstance(text_value, str):
                raise ValueError(
                    f"IndicCorpV2 '{text_field}' value at row {current_row} is not a string"
                )
            if not text_value.strip():
                continue

            if language_field and row.get(language_field) not in (None, ""):
                row_lang, _ = resolve_indiccorp_v2_language(str(row[language_field]))
                if row_lang != language:
                    raise ValueError(
                        f"IndicCorpV2 row language {row[language_field]!r} at row {current_row} "
                        f"does not match configured language {language!r}"
                    )

            raw_id = row.get(id_field) if id_field else None
            record_id = _clean_optional_str(raw_id) or f"{language}:row:{current_row}"
            yield _indiccorp_record(
                text=text_value,
                record_id=record_id,
                language=language,
                source_split=source_split,
                source_format=source_format,
                metadata=metadata,
            )


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _direct_child(element: ET.Element, name: str) -> ET.Element | None:
    for child in element:
        if _local_name(child.tag) == name:
            return child
    return None


def _child_text(element: ET.Element, name: str, default: str = "") -> str:
    child = _direct_child(element, name)
    return (child.text or "").strip() if child is not None else default


def _revision_text(revision: ET.Element) -> tuple[str, str]:
    """Return revision text and content model for legacy or slot-based dumps."""
    text_element = _direct_child(revision, "text")
    if text_element is None:
        slots = _direct_child(revision, "slots")
        if slots is not None:
            slot_elements = [
                slot for slot in slots if _local_name(slot.tag) == "slot"
            ]
            main_slot = next(
                (slot for slot in slot_elements if slot.attrib.get("role") == "main"),
                slot_elements[0] if slot_elements else None,
            )
            if main_slot is not None:
                text_element = _direct_child(main_slot, "text")

    if text_element is None or "deleted" in text_element.attrib:
        return "", ""
    model = _child_text(revision, "model")
    if not model:
        slots = _direct_child(revision, "slots")
        if slots is not None:
            for slot in slots:
                if _local_name(slot.tag) == "slot" and slot.attrib.get("role") == "main":
                    model = _child_text(slot, "model")
                    break
    return text_element.text or "", model


def _open_xml(path: Path):
    if path.suffix.lower() == ".bz2":
        return bz2.open(path, "rb")
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def iter_wikipedia_xml(
    path: str | Path,
    source_metadata: dict[str, Any],
    *,
    wiki_code: str,
    include_non_main_namespace: bool = False,
    include_redirects: bool = False,
    max_pages: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream pages-articles XML while retaining raw, non-training-ready wikitext."""
    metadata = _required_metadata(source_metadata)
    if not re.fullmatch(r"[a-z0-9-]+wiki", wiki_code):
        raise ValueError("wiki_code must be an edition code such as 'enwiki' or 'hiwiki'")
    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be a positive integer")

    language_code = wiki_code[:-4]
    source_path = Path(path)
    emitted = 0

    with _open_xml(source_path) as handle:
        context = ET.iterparse(handle, events=("start", "end"))
        try:
            first_event, root = next(context)
        except StopIteration:
            return
        if first_event != "start":
            raise ValueError("Invalid Wikimedia XML: missing root element")

        for event, element in context:
            if event != "end" or _local_name(element.tag) != "page":
                continue

            title = _child_text(element, "title")
            page_id = _child_text(element, "id")
            namespace_text = _child_text(element, "ns", "0")
            try:
                namespace = int(namespace_text)
            except ValueError as exc:
                raise ValueError(f"Invalid Wikimedia namespace for page {page_id or title!r}") from exc

            redirect = _direct_child(element, "redirect") is not None
            revisions = [
                child for child in element if _local_name(child.tag) == "revision"
            ]
            if (
                title
                and page_id
                and revisions
                and (include_non_main_namespace or namespace == 0)
                and (include_redirects or not redirect)
            ):
                revision = revisions[-1]
                revision_id = _child_text(revision, "id")
                text_value, content_model = _revision_text(revision)
                if revision_id and text_value.strip():
                    page_path = quote(title.replace(" ", "_"), safe="()/:")
                    page_url = f"https://{language_code}.wikipedia.org/wiki/{page_path}"
                    source = {
                        "dataset_id": "wikipedia-dumps",
                        "record_id": f"{page_id}:{revision_id}",
                        "version": metadata["version"],
                        "license_id": metadata["license_id"],
                        "source_url": page_url,
                        "catalog_source_url": metadata["source_url"],
                        "terms_url": metadata["terms_url"],
                        "language": language_code,
                        "page_id": page_id,
                        "revision_id": revision_id,
                        "page_title": title,
                        "page_namespace": namespace,
                        "content_model": content_model or "unknown",
                        "text_state": "raw_wikitext",
                    }
                    yield {"text": text_value, "labels": {}, "source": source}
                    emitted += 1
                    if max_pages is not None and emitted >= max_pages:
                        return

            element.clear()
            root.clear()


def write_canonical_jsonl(
    records: Iterable[dict[str, Any]],
    output_path: str | Path,
) -> int:
    """Write canonical records atomically without overwriting an existing file."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    temporary = destination.with_name(destination.name + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)

    count = 0
    try:
        with temporary.open("x", encoding="utf-8", newline="") as handle:
            for record in records:
                if not isinstance(record, dict) or not isinstance(record.get("source"), dict):
                    raise ValueError("Reader emitted a non-canonical record")
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                count += 1
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return count
