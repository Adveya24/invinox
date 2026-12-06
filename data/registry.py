import json
from pathlib import Path


DEFAULT_REGISTRY = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "dataset_registry.json"
)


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


def validate_training_readiness(dataset):
    required = {
        "license_review_status": "cleared",
        "acquisition_status": "acquired",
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
    if not dataset.get("source_version_pin"):
        raise PermissionError("Immutable source version is missing")
    if not dataset.get("files_manifest_uri") or not dataset.get("files_manifest_sha256"):
        raise PermissionError("Acquisition file manifest or its SHA-256 is missing")
    if not dataset.get("ingestion_manifest_sha256"):
        raise PermissionError("Processed-data manifest SHA-256 is missing")
    if not dataset.get("training_approval_note"):
        raise PermissionError("Training approval note is missing")
    return dataset


def require_approved_dataset(dataset_id, path=DEFAULT_REGISTRY):
    dataset = find_dataset(dataset_id, path)
    return validate_training_readiness(dataset)
