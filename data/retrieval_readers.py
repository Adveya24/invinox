"""Offline structured retrieval readers for Invinox non-pretraining datasets.

These readers parse local files for structured retrieval datasets
(``cisa-kev``, ``nist-nvd``, ``data-gov-in``, ``world-bank-open-data``).
They NEVER flatten structured records into generic pretraining prose, never
make network requests, and never fetch linked URLs.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator

from data.raw_readers import _required_metadata


def _write_retrieval_jsonl(
    records: Iterable[dict[str, Any]],
    output_path: str | Path,
) -> int:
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
                if (
                    not isinstance(record, dict)
                    or record.get("record_type") != "structured_retrieval"
                    or not isinstance(record.get("source"), dict)
                    or not record["source"].get("structured_retrieval_only")
                ):
                    raise ValueError("Retrieval reader emitted a non-structured record")
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                count += 1
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return count


def write_retrieval_jsonl(
    records: Iterable[dict[str, Any]],
    output_path: str | Path,
) -> int:
    """Atomically write structured retrieval records without overwriting."""
    return _write_retrieval_jsonl(records, output_path)


def _open_json_source(path: Path) -> Any:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="strict") as handle:
            return json.load(handle)
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        return json.load(handle)


def iter_cisa_kev_records(
    path: str | Path,
    source_metadata: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """Read local CISA KEV JSON or CSV catalogue into structured retrieval records."""
    metadata = _required_metadata(source_metadata)
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    suffix = source_path.suffix.lower()
    if suffix == ".csv":
        with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError("CISA KEV CSV is missing a header row")
            catalog_version = metadata["version"]
            date_released = None
            rows = list(enumerate(reader, start=2))
    else:
        payload = _open_json_source(source_path)
        if not isinstance(payload, dict) or not isinstance(payload.get("vulnerabilities"), list):
            raise ValueError("CISA KEV JSON must contain a 'vulnerabilities' array")
        catalog_version = str(payload.get("catalogVersion") or metadata["version"]).strip()
        date_released = str(payload.get("dateReleased") or "").strip() or None
        rows = list(enumerate(payload["vulnerabilities"], start=0))

    for index, row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Malformed CISA KEV entry at index {index}")
        cve_id = str(row.get("cveID") or row.get("cve_id") or "").strip()
        description = str(row.get("shortDescription") or row.get("description") or "").strip()
        date_added = str(row.get("dateAdded") or row.get("date_added") or "").strip()
        if not cve_id or not description or not date_added:
            raise ValueError(
                f"CISA KEV entry at index {index} missing required cveID/shortDescription/dateAdded"
            )
        yield {
            "record_type": "structured_retrieval",
            "payload": {
                "cve_id": cve_id,
                "vendor_project": str(row.get("vendorProject") or "").strip() or None,
                "product": str(row.get("product") or "").strip() or None,
                "vulnerability_name": str(row.get("vulnerabilityName") or "").strip() or None,
                "short_description": description,
                "date_added": date_added,
                "due_date": str(row.get("dueDate") or "").strip() or None,
                "required_action": str(row.get("requiredAction") or "").strip() or None,
                "known_ransomware_campaign_use": (
                    str(row.get("knownRansomwareCampaignUse") or "").strip() or None
                ),
                "notes": str(row.get("notes") or "").strip() or None,
                "catalog_version": catalog_version,
                "date_released": date_released,
            },
            "source": {
                "dataset_id": "cisa-kev",
                "record_id": cve_id,
                "version": metadata["version"],
                "license_id": metadata["license_id"],
                "source_url": metadata["source_url"],
                "terms_url": metadata["terms_url"],
                "language": "en",
                "structured_retrieval_only": True,
            },
        }


def _verify_nvd_meta_file(data_path: Path, meta_path: Path) -> dict[str, str]:
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)
    meta: dict[str, str] = {}
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip().lower()] = value.strip()
    expected_sha = meta.get("sha256")
    if expected_sha:
        if data_path.suffix.lower() == ".gz":
            with gzip.open(data_path, "rb") as handle:
                actual_sha = hashlib.sha256(handle.read()).hexdigest()
        else:
            actual_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
        if actual_sha.lower() != expected_sha.lower():
            raise PermissionError("NIST NVD .meta SHA-256 mismatch against local feed")
    return meta


def iter_nist_nvd_records(
    path: str | Path,
    source_metadata: dict[str, Any],
    *,
    meta_path: str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Read local NIST NVD 2.0 JSON/JSON.GZ feed into structured retrieval records."""
    metadata = _required_metadata(source_metadata)
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    meta_info: dict[str, str] = {}
    if meta_path is not None:
        meta_info = _verify_nvd_meta_file(source_path, Path(meta_path))

    payload = _open_json_source(source_path)
    if not isinstance(payload, dict) or not isinstance(payload.get("vulnerabilities"), list):
        raise ValueError("NIST NVD 2.0 JSON must contain a 'vulnerabilities' array")

    feed_timestamp = str(payload.get("timestamp") or meta_info.get("lastmodifieddate") or "").strip() or None
    for index, item in enumerate(payload["vulnerabilities"]):
        if not isinstance(item, dict) or not isinstance(item.get("cve"), dict):
            raise ValueError(f"Malformed NIST NVD vulnerability entry at index {index}")
        cve = item["cve"]
        cve_id = str(cve.get("id") or "").strip()
        if not cve_id:
            raise ValueError(f"NIST NVD entry at index {index} is missing cve.id")

        descriptions = [
            {"lang": str(d.get("lang") or ""), "value": str(d.get("value") or "")}
            for d in (cve.get("descriptions") or [])
            if isinstance(d, dict) and str(d.get("value") or "").strip()
        ]
        references = [
            {
                "url": str(ref.get("url") or ""),
                "source": str(ref.get("source") or ""),
                "tags": list(ref.get("tags") or []),
            }
            for ref in (cve.get("references") or [])
            if isinstance(ref, dict) and str(ref.get("url") or "").strip()
        ]
        yield {
            "record_type": "structured_retrieval",
            "payload": {
                "cve_id": cve_id,
                "source_identifier": str(cve.get("sourceIdentifier") or "").strip() or None,
                "published": str(cve.get("published") or "").strip() or None,
                "last_modified": str(cve.get("lastModified") or "").strip() or None,
                "vuln_status": str(cve.get("vulnStatus") or "").strip() or None,
                "descriptions": descriptions,
                "metrics": cve.get("metrics") if isinstance(cve.get("metrics"), dict) else {},
                "weaknesses": cve.get("weaknesses") if isinstance(cve.get("weaknesses"), list) else [],
                "references": references,
                "feed_timestamp": feed_timestamp,
            },
            "source": {
                "dataset_id": "nist-nvd",
                "record_id": cve_id,
                "version": metadata["version"],
                "license_id": metadata["license_id"],
                "source_url": metadata["source_url"],
                "terms_url": metadata["terms_url"],
                "language": "en",
                "structured_retrieval_only": True,
            },
        }


def iter_data_gov_in_records(
    path: str | Path,
    source_metadata: dict[str, Any],
    *,
    dataset_id_pin: str,
    resource_id_pin: str,
    publisher: str,
    revision_date: str,
    unit: str | None = None,
    language: str = "en",
) -> Iterator[dict[str, Any]]:
    """Read a resource-pinned local data.gov.in CSV or JSON export."""
    metadata = _required_metadata(source_metadata)
    for label, val in (
        ("dataset_id_pin", dataset_id_pin),
        ("resource_id_pin", resource_id_pin),
        ("publisher", publisher),
        ("revision_date", revision_date),
    ):
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{label} must be a non-empty string")

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    if source_path.suffix.lower() == ".csv":
        with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError("data.gov.in CSV is missing a header row")
            rows = list(enumerate(reader, start=1))
    else:
        payload = _open_json_source(source_path)
        raw_rows = payload.get("records") if isinstance(payload, dict) else payload
        if not isinstance(raw_rows, list):
            raise ValueError("data.gov.in JSON must be a list or an object with 'records'")
        rows = list(enumerate(raw_rows, start=1))

    for index, row in rows:
        if not isinstance(row, dict) or not row:
            raise ValueError(f"Malformed data.gov.in record at row {index}")
        yield {
            "record_type": "structured_retrieval",
            "payload": {
                "dataset_id": dataset_id_pin.strip(),
                "resource_id": resource_id_pin.strip(),
                "publisher": publisher.strip(),
                "revision_date": revision_date.strip(),
                "unit": unit.strip() if isinstance(unit, str) and unit.strip() else None,
                "fields": dict(row),
            },
            "source": {
                "dataset_id": "data-gov-in",
                "record_id": f"{resource_id_pin.strip()}:row:{index}",
                "version": metadata["version"],
                "license_id": metadata["license_id"],
                "source_url": metadata["source_url"],
                "terms_url": metadata["terms_url"],
                "language": language,
                "structured_retrieval_only": True,
            },
        }


def iter_world_bank_records(
    path: str | Path,
    source_metadata: dict[str, Any],
    *,
    indicator_id: str,
    unit: str,
    retrieved_at: str,
) -> Iterator[dict[str, Any]]:
    """Read local World Bank Open Data JSON/CSV observations preserving units and nulls."""
    metadata = _required_metadata(source_metadata)
    for label, val in (
        ("indicator_id", indicator_id),
        ("unit", unit),
        ("retrieved_at", retrieved_at),
    ):
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{label} must be a non-empty string")

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)

    if source_path.suffix.lower() == ".csv":
        with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError("World Bank CSV is missing a header row")
            raw_rows = list(reader)
    else:
        payload = _open_json_source(source_path)
        if isinstance(payload, list) and len(payload) == 2 and isinstance(payload[1], list):
            raw_rows = payload[1]
        elif isinstance(payload, dict) and isinstance(payload.get("observations"), list):
            raw_rows = payload["observations"]
        elif isinstance(payload, list):
            raw_rows = payload
        else:
            raise ValueError("Unsupported World Bank JSON structure")

    for index, row in enumerate(raw_rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Malformed World Bank entry at row {index}")
        country_raw = row.get("countryiso3code") or row.get("country_id") or (
            row.get("country", {}).get("id") if isinstance(row.get("country"), dict) else row.get("country")
        )
        country_id = str(country_raw or "").strip()
        period = str(row.get("date") or row.get("period") or row.get("year") or "").strip()
        row_indicator = row.get("indicator_id") or (
            row.get("indicator", {}).get("id") if isinstance(row.get("indicator"), dict) else row.get("indicator")
        ) or indicator_id
        row_indicator = str(row_indicator).strip()
        if row_indicator != indicator_id.strip():
            raise ValueError(
                f"World Bank row {index} indicator {row_indicator!r} conflicts with {indicator_id!r}"
            )
        if not country_id or not period:
            raise ValueError(f"World Bank row {index} missing country_id or period")

        raw_val = row.get("value")
        if raw_val in (None, "", "NA", ".."):
            value: float | None = None
        else:
            try:
                value = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"World Bank row {index} has non-numeric value") from exc

        yield {
            "record_type": "structured_retrieval",
            "payload": {
                "indicator_id": indicator_id.strip(),
                "country_id": country_id,
                "period": period,
                "value": value,
                "unit": unit.strip(),
                "retrieved_at": retrieved_at.strip(),
            },
            "source": {
                "dataset_id": "world-bank-open-data",
                "record_id": f"{indicator_id.strip()}:{country_id}:{period}",
                "version": metadata["version"],
                "license_id": metadata["license_id"],
                "source_url": metadata["source_url"],
                "terms_url": metadata["terms_url"],
                "language": "en",
                "structured_retrieval_only": True,
            },
        }
