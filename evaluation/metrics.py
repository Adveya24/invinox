"""Data-quality metrics aggregation and split-leakage verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _load_optional_json(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8"))


def compute_data_quality_report(
    *,
    preparation_manifest: str | Path | None = None,
    privacy_summary: str | Path | None = None,
    dedup_manifest: str | Path | None = None,
    language_report: str | Path | None = None,
    tokenizer_eval_report: str | Path | None = None,
    tokenized_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Aggregate data-quality metrics across pipeline stage reports."""
    prep = _load_optional_json(preparation_manifest)
    priv = _load_optional_json(privacy_summary)
    dedup = _load_optional_json(dedup_manifest)
    lang = _load_optional_json(language_report)
    tok_eval = _load_optional_json(tokenizer_eval_report)
    shards = _load_optional_json(tokenized_manifest)

    priv_input = max(int(priv.get("input_records", 0)), 1)
    quarantined = int(priv.get("quarantined", 0))
    quarantine_rate = round(quarantined / priv_input, 6) if priv else 0.0

    total_docs = max(int(shards.get("total_documents", 0)), 1)
    total_tokens = int(shards.get("total_tokens", 0))
    dropped_by_split = shards.get("dropped_tokens_by_split") or {}
    dropped_total = sum(int(v) for v in dropped_by_split.values())
    avg_doc_tokens = round(total_tokens / total_docs, 2) if shards else 0.0

    return {
        "exact_duplicates": int(dedup.get("exact_duplicates", prep.get("duplicates", 0))),
        "near_duplicates_removed": int(dedup.get("near_duplicates_removed", 0)),
        "cross_source_duplicate_clusters": int(dedup.get("cross_source_duplicate_clusters", 0)),
        "pii_detections": int(priv.get("total_findings", 0)),
        "pii_category_counts": priv.get("category_counts", {}),
        "quarantined_records": quarantined,
        "quarantine_rate": quarantine_rate,
        "empty_or_invalid_records": int(prep.get("malformed", 0)) + int(prep.get("rejected", 0)) + int(dedup.get("malformed", 0)),
        "language_distribution": shards.get("language_distribution") or lang.get("natural_tokens_per_language") or prep.get("language_counts", {}),
        "source_distribution": lang.get("natural_tokens_per_source", {}),
        "token_fertility_by_language": {
            k: v.get("tokens_per_word")
            for k, v in (tok_eval.get("fertility_by_category") or {}).items()
        },
        "sequence_length": shards.get("sequence_length"),
        "average_tokens_per_document": avg_doc_tokens,
        "dropped_tokens_by_split": dropped_by_split,
        "total_dropped_tokens": dropped_total,
        "padded_tokens_by_split": shards.get("padded_tokens_by_split", {}),
        "split_document_counts": {
            k: v.get("documents", 0)
            for k, v in (shards.get("splits") or {}).items()
        },
    }


def verify_no_split_leakage(
    split_files: dict[str, str | Path],
) -> dict[str, Any]:
    """Verify zero exact-text SHA-256 or dedup-cluster-ID overlap across splits."""
    hashes_by_split: dict[str, set[str]] = {}
    clusters_by_split: dict[str, set[str]] = {}

    for split_name, path in split_files.items():
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(p)
        hashes: set[str] = set()
        clusters: set[str] = set()
        with p.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                text = rec.get("text", "")
                source = rec.get("source") or {}
                digest = source.get("exact_sha256") or hashlib.sha256(text.encode("utf-8")).hexdigest()
                hashes.add(str(digest))
                if source.get("dedup_cluster_id"):
                    clusters.add(str(source["dedup_cluster_id"]))
        hashes_by_split[split_name] = hashes
        clusters_by_split[split_name] = clusters

    overlaps: list[dict[str, Any]] = []
    names = sorted(split_files)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            hash_overlap = len(hashes_by_split[a] & hashes_by_split[b])
            cluster_overlap = len(clusters_by_split[a] & clusters_by_split[b])
            if hash_overlap > 0 or cluster_overlap > 0:
                overlaps.append({
                    "splits": [a, b],
                    "exact_hash_overlap": hash_overlap,
                    "cluster_id_overlap": cluster_overlap,
                })

    return {
        "leakage_free": len(overlaps) == 0,
        "overlaps": overlaps,
        "split_unique_hashes": {k: len(v) for k, v in sorted(hashes_by_split.items())},
    }
