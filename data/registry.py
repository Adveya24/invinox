"""Fail-closed dataset registry and pipeline permission checks."""
import json
import re
from pathlib import Path


DEFAULT_REGISTRY = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "dataset_registry.json"
)
SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")


def load_registry(path=DEFAULT_REGISTRY):
    with Path(path).open("r", encoding="utf-8") as file:
        registry = json.load(file)
    if registry.get("schema_version") != 1:
        raise ValueError("Unsupported registry schema version")
    if not isinstance(registry.get("datasets"), list):
        raise ValueError("Invalid dataset registry")
    ids = [item.get("id") for item in registry["datasets"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset registry contains duplicate IDs")
    return registry


def find_dataset(dataset_id, path=DEFAULT_REGISTRY):
    registry = load_registry(path)
    matches = [item for item in registry["datasets"] if item.get("id") == dataset_id]
    if len(matches) != 1:
        raise ValueError(f"Dataset '{dataset_id}' not found or duplicated")
    return matches[0]


def _require_manifest(dataset):
    if not dataset.get("files_manifest_uri"):
        raise PermissionError("Acquisition file manifest location is missing")
    if not SHA256_RE.fullmatch(dataset.get("files_manifest_sha256") or ""):
        raise PermissionError("Acquisition manifest SHA-256 is missing or malformed")


def require_ingestion_authorized(dataset_id, path=DEFAULT_REGISTRY):
    dataset = find_dataset(dataset_id, path)
    requirements = {
        "status": "candidate",
        "license_review_status": "cleared",
        "acquisition_status": "acquired",
        "download_status": "acquired",
        "ingestion_status": "authorized",
    }
    for field, expected in requirements.items():
        actual = dataset.get(field)
        if actual != expected:
            raise PermissionError(
                f"Dataset '{dataset_id}' cannot be ingested: "
                f"{field} must be '{expected}', found '{actual}'"
            )
    if not dataset.get("license_review_note") or not dataset.get("license_evidence_url"):
        raise PermissionError("Recorded rights-review evidence is missing")
    if not dataset.get("source_version_pin") or not dataset.get("source_file_selection"):
        raise PermissionError("Immutable source version and exact file selection are missing")
    _require_manifest(dataset)
    return dataset


def validate_training_readiness(dataset):
    required = {
        "status": "candidate",
        "license_review_status": "cleared",
        "acquisition_status": "acquired",
        "download_status": "acquired",
        "ingestion_status": "ingested",
        "training_status": "approved",
    }
    for field, expected in required.items():
        actual = dataset.get(field)
        if actual != expected:
            raise PermissionError(
                f"Dataset '{dataset.get('id')}' is not training-ready: "
                f"{field} must be '{expected}', found '{actual}'"
            )

    if not dataset.get("license_review_note") or not dataset.get("license_evidence_url"):
        raise PermissionError("Recorded rights review evidence is missing")
    if not dataset.get("source_version_pin") or not dataset.get("source_file_selection"):
        raise PermissionError("Immutable source version and file selection are missing")
    _require_manifest(dataset)
    if not SHA256_RE.fullmatch(dataset.get("ingestion_manifest_sha256") or ""):
        raise PermissionError("Processed-data manifest SHA-256 is missing or malformed")
    if not dataset.get("processing_audit_note"):
        raise PermissionError("Processing and quality audit note is missing")
    if not dataset.get("training_approval_note"):
        raise PermissionError("Training approval note is missing")
    return dataset


def require_approved_dataset(dataset_id, path=DEFAULT_REGISTRY):
    return validate_training_readiness(find_dataset(dataset_id, path))
