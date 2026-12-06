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

    return registry


def find_dataset(dataset_id, path=DEFAULT_REGISTRY):
    registry = load_registry(path)

    matches = [
        item for item in registry["datasets"]
        if item.get("id") == dataset_id
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Dataset '{dataset_id}' not found or duplicated"
        )

    return matches[0]


def require_approved_dataset(dataset_id, path=DEFAULT_REGISTRY):
    dataset = find_dataset(dataset_id, path)

    if dataset.get("status") != "approved":
        raise PermissionError(
            f"Dataset '{dataset_id}' is not approved for training"
        )

    if dataset.get("license_review_status") != "recorded":
        raise PermissionError(
            f"Dataset '{dataset_id}' has no recorded licence review"
        )

    if not dataset.get("license_review_note"):
        raise PermissionError(
            "Licence review note is missing"
        )

    return dataset
