"""Offline raw-source readers for Invinox dataset files.

Readers only parse files already present on local storage. They never download,
fetch, or approve datasets. Use scripts/read_dataset.py for the registry-gated
command-line entry point.
"""
from __future__ import annotations

import bz2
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
            "FineWeb-Edu Parquet reading requires PyArrow. Install it with "
            "python -m pip install -r requirements-parquet.txt."
        ) from exc
    return parquet


def _json_scalar(value: Any) -> Any:
    """Keep supported metadata JSON-safe without serialising complex payloads."""
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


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
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    parquet = _load_pyarrow_parquet()
    parquet_file = parquet.ParquetFile(source_path)
    available = set(parquet_file.schema_arrow.names)
    if "text" not in available:
        raise ValueError("FineWeb-Edu Parquet shard is missing required 'text' column")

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
                text_value = ""
            if not isinstance(text_value, str):
                raise ValueError(
                    f"FineWeb-Edu text value at row {current_row} is not a string"
                )

            raw_id = row.get("id")
            record_id = str(raw_id) if raw_id not in (None, "") else f"row:{current_row}"
            document_url = row.get("url")
            language = row.get("language")
            source = {
                "dataset_id": "fineweb-edu",
                "record_id": record_id,
                "version": metadata["version"],
                "license_id": metadata["license_id"],
                "source_url": _json_scalar(document_url) or metadata["source_url"],
                "catalog_source_url": metadata["source_url"],
                "terms_url": metadata["terms_url"],
                "language": _json_scalar(language),
                "document_url": _json_scalar(document_url),
                "date": _json_scalar(row.get("date")),
                "dump": _json_scalar(row.get("dump")),
                "language_score": _json_scalar(row.get("language_score")),
                "educational_score": _json_scalar(row.get("score")),
                "token_count": _json_scalar(row.get("token_count")),
            }
            yield {"text": text_value, "labels": {}, "source": source}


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
