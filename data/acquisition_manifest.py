"""Offline verification of a local file against the approved acquisition manifest."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")


def _file_digest(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _basename(value: str) -> str:
    return value.replace("\\", "/").rsplit("/", 1)[-1]


def verify_manifest_for_input(
    manifest_path: str | Path,
    input_path: str | Path,
    approved_dataset: dict[str, Any],
) -> dict[str, Any]:
    """Verify manifest identity and the exact local input file.

    The manifest itself must match the SHA-256 recorded in the dataset registry.
    Its selected file entry must match the input basename, byte size and SHA-256.
    No remote manifest retrieval is attempted.
    """
    manifest_file = Path(manifest_path)
    source_file = Path(input_path)
    if not source_file.is_file():
        raise FileNotFoundError(source_file)
    if not manifest_file.is_file():
        raise FileNotFoundError(manifest_file)

    expected_manifest_hash = str(approved_dataset.get("files_manifest_sha256") or "")
    if not SHA256_RE.fullmatch(expected_manifest_hash):
        raise PermissionError("Registry acquisition manifest SHA-256 is missing or malformed")

    manifest_bytes = manifest_file.read_bytes()
    actual_manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if actual_manifest_hash.lower() != expected_manifest_hash.lower():
        raise PermissionError("Local acquisition manifest SHA-256 does not match the registry SHA-256")

    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Acquisition manifest must be valid UTF-8 JSON") from exc

    if not isinstance(manifest, dict):
        raise ValueError("Acquisition manifest root must be a JSON object")

    dataset_id = approved_dataset.get("id")
    source_version = approved_dataset.get("source_version_pin")
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported acquisition manifest schema version")
    if manifest.get("dataset_id") != dataset_id:
        raise PermissionError("Acquisition manifest dataset ID does not match registry")
    if manifest.get("source_version") != source_version:
        raise PermissionError("Acquisition manifest source version does not match registry")
    selected_files = str(approved_dataset.get("source_file_selection") or "").strip()
    if not selected_files or manifest.get("source_file_selection") != selected_files:
        raise PermissionError("Acquisition manifest file selection does not match registry")

    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Acquisition manifest must contain a non-empty files array")

    input_name = source_file.name
    matches = [
        item for item in files
        if isinstance(item, dict)
        and isinstance(item.get("path"), str)
        and _basename(item["path"]) == input_name
    ]
    if len(matches) != 1:
        raise PermissionError(
            "Local input must match exactly one file entry by basename in the approved manifest"
        )

    entry = matches[0]
    expected_file_hash = str(entry.get("sha256") or "")
    expected_size = entry.get("size_bytes")
    if not SHA256_RE.fullmatch(expected_file_hash):
        raise ValueError("Manifest file entry has a missing or malformed SHA-256")
    if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
        raise ValueError("Manifest file entry has an invalid size_bytes value")

    actual_file_hash, actual_size = _file_digest(source_file)
    if actual_file_hash.lower() != expected_file_hash.lower():
        raise PermissionError("Local input SHA-256 does not match the approved acquisition manifest")
    if actual_size != expected_size:
        raise PermissionError("Local input size does not match the approved acquisition manifest")

    return {
        "path": entry["path"],
        "size_bytes": actual_size,
        "sha256": actual_file_hash,
    }
