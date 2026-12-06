"""Offline, approval-gated preparation of canonical Invinox JSONL records.

No network access or provider downloads occur here. Source-specific readers must
first produce the canonical JSONL schema documented in docs/data_preparation.md.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from data.source_adapters import get_adapter


CLASSIFIER_DATASETS = {"uci-sms-spam", "phishing-email-curated"}
PRIVACY_HOLD_DATASETS = {"phishing-email-curated"}
SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")


def clean_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).replace("\x00", "")
    value = "".join(
        char if unicodedata.category(char) != "Cc" or char in "\n\t\r" else " "
        for char in value
    )
    return re.sub(r"\s+", " ", value).strip()


def detect_script(text: str) -> str:
    """Return a script hint, not a language identification."""
    counts: Counter[str] = Counter()
    for char in text:
        cp = ord(char)
        if 0x0900 <= cp <= 0x097F:
            counts["Devanagari"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["Bengali-Assamese"] += 1
        elif 0x0A00 <= cp <= 0x0A7F:
            counts["Gurmukhi"] += 1
        elif 0x0A80 <= cp <= 0x0AFF:
            counts["Gujarati"] += 1
        elif 0x0B00 <= cp <= 0x0B7F:
            counts["Odia"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["Tamil"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["Telugu"] += 1
        elif 0x0C80 <= cp <= 0x0CFF:
            counts["Kannada"] += 1
        elif 0x0D00 <= cp <= 0x0D7F:
            counts["Malayalam"] += 1
        elif 0x0600 <= cp <= 0x06FF:
            counts["Arabic-script"] += 1
        elif ("LATIN" in unicodedata.name(char, "")) and char.isalpha():
            counts["Latin"] += 1
        elif char.isalpha():
            counts["Other"] += 1
    return counts.most_common(1)[0][0] if counts else "Unknown"


def _canonical_labels(value: Any, purpose: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        return {"label": value.strip()} if value.strip() else {}
    if isinstance(value, dict):
        return {
            str(key): item
            for key, item in sorted(value.items())
            if item is not None and str(item).strip()
        }
    raise ValueError("labels must be a string, JSON object, or null")


def _validate_canonical_record(record: Any, dataset_id: str, purpose: str) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(record, dict):
        return None, "record_not_object"
    text = record.get("text")
    if not isinstance(text, str):
        return None, "missing_text"
    text = clean_text(text)
    if not text:
        return None, "empty_text"
    source = record.get("source")
    if not isinstance(source, dict):
        return None, "missing_source_metadata"
    if source.get("dataset_id") != dataset_id:
        return None, "source_dataset_id_mismatch"
    if source.get("text_state") == "raw_wikitext":
        return None, "source_text_not_training_ready"
    if dataset_id == "wikipedia-dumps" and source.get("text_state") != "rendered_plain_text":
        return None, "source_text_not_training_ready"

    try:
        labels = _canonical_labels(record.get("labels"), purpose)
    except ValueError:
        return None, "invalid_labels"

    if purpose == "pretraining" and labels:
        return None, "labels_not_allowed_in_pretraining"
    if purpose == "classification" and not labels:
        return None, "classification_label_missing"

    return {
        "text": text,
        "labels": labels,
        "source": source,
        "language_script": detect_script(text),
    }, None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_pretraining(digest: str) -> str:
    bucket = int(digest[:8], 16) % 100
    if bucket == 0:
        return "validation"
    if bucket == 1:
        return "test"
    return "train"


def _split_classification(conn: sqlite3.Connection, output_dir: Path) -> dict[str, int]:
    counts = {
        label: count
        for label, count in conn.execute(
            "SELECT labels_json, COUNT(*) FROM records "
            "WHERE conflict = 0 GROUP BY labels_json ORDER BY labels_json"
        )
    }
    offsets = {label: 0 for label in counts}
    split_counts = {"train": 0, "validation": 0, "test": 0}
    handles = {
        name: (output_dir / f"{name}.jsonl").open("w", encoding="utf-8")
        for name in split_counts
    }

    try:
        cursor = conn.execute(
            "SELECT labels_json, record_json FROM records "
            "WHERE conflict = 0 ORDER BY labels_json, digest"
        )
        for labels_json, record_json in cursor:
            total = counts[labels_json]
            index = offsets[labels_json]
            offsets[labels_json] += 1

            if total < 3:
                # Keep the sole example in train; with two, reserve one test row.
                split = "train" if index < max(1, total - 1) else "test"
            else:
                train_end = max(1, int(total * 0.8))
                val_end = max(train_end + 1, int(total * 0.9))
                if val_end >= total:
                    val_end = total - 1
                if index < train_end:
                    split = "train"
                elif index < val_end:
                    split = "validation"
                else:
                    split = "test"

            handles[split].write(record_json + "\n")
            split_counts[split] += 1
    finally:
        for handle in handles.values():
            handle.close()
    return split_counts


def prepare_normalized_jsonl(
    input_path: str | Path,
    output_dir: str | Path,
    dataset_id: str,
    purpose: str,
    *,
    source_version: str,
    min_chars: int | None = None,
    max_chars: int = 1_000_000,
) -> dict[str, Any]:
    """Prepare canonical JSONL locally after the CLI has checked registry gates.

    This pure pipeline function is also exercised with synthetic fixtures in tests.
    It does not check legal rights itself, fetch URLs, or grant permissions.
    """
    adapter = get_adapter(dataset_id)
    if purpose not in {"pretraining", "classification"}:
        raise ValueError("purpose must be pretraining or classification")
    if adapter.structured_retrieval_only:
        raise ValueError("Structured retrieval sources cannot be flattened into text training")
    if dataset_id in PRIVACY_HOLD_DATASETS or adapter.privacy_hold:
        raise PermissionError(
            f"{dataset_id} processing is disabled until a tested privacy detection/redaction pipeline exists"
        )
    if purpose == "pretraining" and not adapter.pretraining_candidate:
        raise PermissionError(f"{dataset_id} is not configured as a pretraining source")
    if purpose == "classification" and dataset_id not in CLASSIFIER_DATASETS:
        raise PermissionError(f"{dataset_id} is not configured as a classifier source")
    if not source_version.strip():
        raise ValueError("An immutable source version is required")
    if min_chars is None:
        min_chars = 1 if purpose == "classification" else 100
    if min_chars < 1 or max_chars < min_chars:
        raise ValueError("Invalid text length limits")

    source_path = Path(input_path)
    destination = Path(output_dir)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    destination.mkdir(parents=True, exist_ok=True)

    input_hash = _sha256_file(source_path)
    database_path = destination / ".preparation_dedup.sqlite"
    stats = {
        "dataset_id": dataset_id,
        "purpose": purpose,
        "input_records": 0,
        "accepted_unique": 0,
        "duplicates": 0,
        "conflicting_duplicate_labels": 0,
        "rejected": 0,
        "malformed": 0,
        "rejection_reasons": {},
        "script_counts": {},
        "language_counts": {},
        "split_counts": {},
        "input_sha256": input_hash,
        "source_version": source_version,
    }
    reject_reasons: Counter[str] = Counter()
    scripts: Counter[str] = Counter()
    languages: Counter[str] = Counter()

    if database_path.exists():
        database_path.unlink()
    conn = sqlite3.connect(database_path)
    try:
        conn.execute(
            "CREATE TABLE records ("
            "digest TEXT PRIMARY KEY, labels_json TEXT NOT NULL, "
            "record_json TEXT NOT NULL, script TEXT NOT NULL, "
            "conflict INTEGER NOT NULL DEFAULT 0)"
        )
        with source_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stats["input_records"] += 1
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    stats["malformed"] += 1
                    continue

                # Check the immutable source version before generic record
                # validation so the report records the precise failure reason.
                if isinstance(raw, dict):
                    source_meta = raw.get("source")
                    if (
                        isinstance(source_meta, dict)
                        and source_meta.get("dataset_id") == dataset_id
                        and source_meta.get("version") != source_version
                    ):
                        stats["rejected"] += 1
                        reject_reasons["source_version_mismatch"] += 1
                        continue

                normalized, error = _validate_canonical_record(raw, dataset_id, purpose)
                if error:
                    stats["rejected"] += 1
                    reject_reasons[error] += 1
                    continue

                text = normalized["text"]
                if len(text) < min_chars or len(text) > max_chars:
                    stats["rejected"] += 1
                    reject_reasons["text_length_out_of_range"] += 1
                    continue
                alphanumeric = sum(char.isalnum() for char in text)
                if alphanumeric / max(len(text), 1) < 0.25:
                    stats["rejected"] += 1
                    reject_reasons["low_alphanumeric_ratio"] += 1
                    continue
                if re.search(r"(.)\1{80,}", text):
                    stats["rejected"] += 1
                    reject_reasons["excessive_repeated_character"] += 1
                    continue

                if normalized["source"].get("version") != source_version:
                    stats["rejected"] += 1
                    reject_reasons["source_version_mismatch"] += 1
                    continue

                digest = _sha256_text(text)
                labels_json = json.dumps(
                    normalized["labels"], ensure_ascii=False,
                    sort_keys=True, separators=(",", ":")
                )
                existing = conn.execute(
                    "SELECT labels_json FROM records WHERE digest = ?", (digest,)
                ).fetchone()
                if existing:
                    if existing[0] != labels_json:
                        conn.execute(
                            "UPDATE records SET conflict = 1 WHERE digest = ?", (digest,)
                        )
                        stats["conflicting_duplicate_labels"] += 1
                    else:
                        stats["duplicates"] += 1
                    continue

                record_json = json.dumps(
                    normalized, ensure_ascii=False, sort_keys=True
                )
                conn.execute(
                    "INSERT INTO records(digest, labels_json, record_json, script) "
                    "VALUES (?, ?, ?, ?)",
                    (digest, labels_json, record_json, normalized["language_script"]),
                )
                scripts[normalized["language_script"]] += 1
                lang = normalized["source"].get("language")
                if lang:
                    languages[str(lang)] += 1

        conn.commit()
        stats["accepted_unique"] = conn.execute(
            "SELECT COUNT(*) FROM records WHERE conflict = 0"
        ).fetchone()[0]

        if purpose == "classification":
            stats["split_counts"] = _split_classification(conn, destination)
        else:
            stats["split_counts"] = {"train": 0, "validation": 0, "test": 0}
            split_handles = {
                name: (destination / f"{name}.jsonl").open("w", encoding="utf-8")
                for name in ("train", "validation", "test")
            }
            try:
                for digest, record_json in conn.execute(
                    "SELECT digest, record_json FROM records WHERE conflict = 0 ORDER BY digest"
                ):
                    split_name = _split_pretraining(digest)
                    split_handles[split_name].write(record_json + "\n")
                    stats["split_counts"][split_name] += 1
            finally:
                for handle in split_handles.values():
                    handle.close()

        stats["rejection_reasons"] = dict(sorted(reject_reasons.items()))
        stats["script_counts"] = dict(sorted(scripts.items()))
        stats["language_counts"] = dict(sorted(languages.items()))
    finally:
        conn.close()

    output_hashes = {}
    for split_name in ("train", "validation", "test"):
        output_file = destination / f"{split_name}.jsonl"
        output_hashes[output_file.name] = _sha256_file(output_file)

    stats["output_sha256"] = output_hashes
    stats["pipeline"] = "invinox_normalized_jsonl_v1"
    stats["note"] = (
        "Local preparation only. This report does not grant rights, acquisition, "
        "ingestion or training approval."
    )
    manifest_path = destination / "preparation_manifest.json"
    manifest_path.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    stats["manifest_path"] = str(manifest_path)
    return stats
