"""Disk-backed exact and MinHash+LSH near-duplicate detection and group-aware splitting.

Uses SQLite for out-of-core exact SHA-256 and LSH band indexing so large corpora
do not need to fit in RAM. Supports cross-source duplicate detection, provenance
reporting, language/script-aware shingling, and leakage-free cluster splitting.

Known limitations (documented for auditability):
- Short texts below ``min_tokens_for_near_dedup`` undergo exact SHA-256
  deduplication only, avoiding false positives on short messages.
- MinHash+LSH approximates shingle Jaccard similarity; heavily paraphrased texts
  with low n-gram overlap may be missed (false negatives), while texts sharing
  long boilerplate templates can occasionally cluster (false positives).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import struct
from typing import Any, Iterable
import unicodedata


WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


@dataclass(frozen=True)
class DedupConfig:
    shingle_size: int = 4
    num_perm: int = 128
    num_bands: int = 16
    jaccard_threshold: float = 0.70
    min_tokens_for_near_dedup: int = 12
    isolate_by_script: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if self.shingle_size < 1:
            raise ValueError("shingle_size must be >= 1")
        if self.num_perm < 16 or self.num_bands < 1 or self.num_perm % self.num_bands != 0:
            raise ValueError("num_perm must be divisible by num_bands")
        if not (0.0 < self.jaccard_threshold <= 1.0):
            raise ValueError("jaccard_threshold must be in (0, 1]")
        if self.min_tokens_for_near_dedup < 1:
            raise ValueError("min_tokens_for_near_dedup must be >= 1")


def normalize_for_dedup(text: str) -> str:
    """Apply NFKC Unicode normalization and conservative whitespace normalization."""
    normalized = unicodedata.normalize("NFKC", text).replace("\x00", "")
    normalized = "".join(
        ch if unicodedata.category(ch) != "Cc" or ch in "\n\t\r" else " "
        for ch in normalized
    )
    return re.sub(r"\s+", " ", normalized).strip()


def _detect_script_bucket(text: str) -> str:
    counts: Counter[str] = Counter()
    for ch in text:
        cp = ord(ch)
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
        elif ch.isalpha() and ord(ch) < 128:
            counts["Latin"] += 1
        elif ch.isalpha():
            counts["Other"] += 1
    return counts.most_common(1)[0][0] if counts else "Unknown"


def tokenize_for_shingles(text: str, language: str | None = None) -> list[str]:
    """Tokenize Unicode text into case-folded words preserving Indic combining marks."""
    folded = text.casefold() if (not language or language in {"en", "Latin"}) else text
    # Keep letters, combining marks (Indic matras/halant), and digits as word units.
    tokens: list[str] = []
    current: list[str] = []
    for ch in folded:
        cat = unicodedata.category(ch)
        if cat[0] in {"L", "M", "N"}:
            current.append(ch)
        else:
            if current:
                tokens.append("".join(current))
                current = []
    if current:
        tokens.append("".join(current))
    return tokens


def word_shingles(tokens: list[str], shingle_size: int) -> set[str]:
    if len(tokens) < shingle_size:
        return set()
    return {
        " ".join(tokens[i:i + shingle_size])
        for i in range(len(tokens) - shingle_size + 1)
    }


def _hash64(value: str, salt: bytes) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8, person=salt).digest()
    return int.from_bytes(digest, "little", signed=False)


def _permutation_params(num_perm: int, seed: int) -> list[tuple[int, int]]:
    params: list[tuple[int, int]] = []
    mask64 = (1 << 64) - 1
    for i in range(num_perm):
        seed_bytes = f"{seed}:{i}".encode("utf-8")
        h = hashlib.sha256(seed_bytes).digest()
        a = int.from_bytes(h[:8], "little") | 1  # odd multiplier mod 2^64
        b = int.from_bytes(h[8:16], "little") & mask64
        params.append((a, b))
    return params


def compute_minhash(
    shingles: set[str],
    *,
    num_perm: int = 128,
    seed: int = 42,
) -> list[int]:
    """Compute a deterministic MinHash signature over word shingles."""
    if not shingles:
        return []
    mask64 = (1 << 64) - 1
    base_hashes = [_hash64(s, b"invxshgl") for s in shingles]
    params = _permutation_params(num_perm, seed)
    signature: list[int] = []
    for a, b in params:
        min_val = mask64
        for hv in base_hashes:
            val = (a * hv + b) & mask64
            if val < min_val:
                min_val = val
        signature.append(min_val)
    return signature


def estimate_jaccard(sig_a: list[int], sig_b: list[int]) -> float:
    if not sig_a or len(sig_a) != len(sig_b):
        return 0.0
    matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
    return matches / float(len(sig_a))


def _pack_signature(sig: list[int]) -> bytes:
    return struct.pack(f"<{len(sig)}Q", *sig)


def _unpack_signature(blob: bytes) -> list[int]:
    count = len(blob) // 8
    return list(struct.unpack(f"<{count}Q", blob))


def _lsh_band_hashes(
    signature: list[int],
    num_bands: int,
    partition_prefix: str,
) -> list[tuple[int, str]]:
    rows_per_band = len(signature) // num_bands
    bands: list[tuple[int, str]] = []
    for band_idx in range(num_bands):
        start = band_idx * rows_per_band
        chunk = signature[start:start + rows_per_band]
        payload = struct.pack(f"<{rows_per_band}Q", *chunk)
        digest = hashlib.blake2b(
            f"{partition_prefix}:{band_idx}:".encode("utf-8") + payload,
            digest_size=16,
        ).hexdigest()
        bands.append((band_idx, digest))
    return bands


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def add(self, x: int) -> None:
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: int) -> int:
        self.add(x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        root = min(ra, rb)
        other = max(ra, rb)
        self.parent[other] = root
        return root


def _assign_cluster_split(cluster_key: str) -> str:
    digest = hashlib.sha256(cluster_key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket == 0:
        return "validation"
    if bucket == 1:
        return "test"
    return "train"


def deduplicate_jsonl_streams(
    input_paths: Iterable[str | Path],
    output_dir: str | Path,
    *,
    config: DedupConfig | None = None,
    split_mode: str = "pretraining",
    sqlite_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run disk-backed exact + near-duplicate detection and group-aware splitting.

    Inputs may span multiple sources so cross-source duplicates are detected and
    reported in ``dedup_provenance.jsonl`` without leaking across splits.
    """
    cfg = config or DedupConfig()
    if split_mode not in {"pretraining", "single_output"}:
        raise ValueError("split_mode must be 'pretraining' or 'single_output'")

    sources = [Path(p) for p in input_paths]
    if not sources:
        raise ValueError("At least one input JSONL file is required")
    for src in sources:
        if not src.is_file():
            raise FileNotFoundError(src)

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    db_file = Path(sqlite_path) if sqlite_path else (dest / ".dedup_index.sqlite")
    if db_file.exists():
        db_file.unlink()

    conn = sqlite3.connect(db_file)
    uf = _UnionFind()
    stats: dict[str, Any] = {
        "input_records": 0,
        "exact_unique_records": 0,
        "exact_duplicates": 0,
        "near_duplicate_clusters": 0,
        "near_duplicates_removed": 0,
        "cross_source_duplicate_clusters": 0,
        "kept_unique": 0,
        "short_text_exact_only": 0,
        "malformed": 0,
        "split_counts": {"train": 0, "validation": 0, "test": 0} if split_mode == "pretraining" else {"all": 0},
        "config": {
            "shingle_size": cfg.shingle_size,
            "num_perm": cfg.num_perm,
            "num_bands": cfg.num_bands,
            "jaccard_threshold": cfg.jaccard_threshold,
            "min_tokens_for_near_dedup": cfg.min_tokens_for_near_dedup,
            "isolate_by_script": cfg.isolate_by_script,
            "seed": cfg.seed,
        },
        "limitations": (
            "Short texts below min_tokens_for_near_dedup receive exact SHA-256 dedup only "
            "to prevent false positives. Paraphrased rewrites with low n-gram overlap may not "
            "trigger MinHash+LSH (false negative), while shared template headers can raise "
            "similarity (false positive)."
        ),
    }

    exact_dups_by_canonical: dict[int, list[dict[str, Any]]] = defaultdict(list)

    try:
        conn.execute(
            "CREATE TABLE documents ("
            "doc_index INTEGER PRIMARY KEY, "
            "exact_sha256 TEXT UNIQUE NOT NULL, "
            "dataset_id TEXT, "
            "record_id TEXT, "
            "language TEXT, "
            "script TEXT, "
            "token_count INTEGER NOT NULL, "
            "sig_blob BLOB, "
            "record_json TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE lsh_buckets ("
            "band_id INTEGER NOT NULL, "
            "band_hash TEXT NOT NULL, "
            "doc_index INTEGER NOT NULL)"
        )
        conn.execute("CREATE INDEX idx_lsh_band ON lsh_buckets(band_id, band_hash)")

        doc_counter = 0
        for src in sources:
            with src.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    stats["input_records"] += 1
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        stats["malformed"] += 1
                        continue
                    if not isinstance(rec, dict) or not isinstance(rec.get("text"), str):
                        stats["malformed"] += 1
                        continue

                    norm_text = normalize_for_dedup(rec["text"])
                    if not norm_text:
                        stats["malformed"] += 1
                        continue

                    source_meta = dict(rec.get("source") or {})
                    dataset_id = str(source_meta.get("dataset_id") or src.stem)
                    record_id = str(source_meta.get("record_id") or f"row:{stats['input_records']}")
                    language = source_meta.get("language")
                    script = _detect_script_bucket(norm_text)
                    exact_sha = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()

                    existing = conn.execute(
                        "SELECT doc_index FROM documents WHERE exact_sha256 = ?",
                        (exact_sha,),
                    ).fetchone()
                    if existing is not None:
                        stats["exact_duplicates"] += 1
                        exact_dups_by_canonical[existing[0]].append(
                            {
                                "dataset_id": dataset_id,
                                "record_id": record_id,
                                "match_type": "exact_sha256",
                            }
                        )
                        continue

                    doc_counter += 1
                    doc_index = doc_counter
                    uf.add(doc_index)
                    tokens = tokenize_for_shingles(norm_text, language=str(language) if language else None)
                    token_count = len(tokens)
                    sig_blob: bytes | None = None

                    if token_count < cfg.min_tokens_for_near_dedup:
                        stats["short_text_exact_only"] += 1
                    else:
                        shingles = word_shingles(tokens, cfg.shingle_size)
                        if shingles:
                            sig = compute_minhash(shingles, num_perm=cfg.num_perm, seed=cfg.seed)
                            sig_blob = _pack_signature(sig)
                            partition = script if cfg.isolate_by_script else "all"
                            bands = _lsh_band_hashes(sig, cfg.num_bands, partition)

                            candidate_ids: set[int] = set()
                            for band_id, band_hash in bands:
                                for (cand_id,) in conn.execute(
                                    "SELECT doc_index FROM lsh_buckets WHERE band_id = ? AND band_hash = ?",
                                    (band_id, band_hash),
                                ):
                                    candidate_ids.add(cand_id)

                            for cand_id in sorted(candidate_ids):
                                row_cand = conn.execute(
                                    "SELECT sig_blob, script FROM documents WHERE doc_index = ?",
                                    (cand_id,),
                                ).fetchone()
                                if row_cand is None or row_cand[0] is None:
                                    continue
                                if cfg.isolate_by_script and row_cand[1] != script:
                                    continue
                                cand_sig = _unpack_signature(row_cand[0])
                                if estimate_jaccard(sig, cand_sig) >= cfg.jaccard_threshold:
                                    uf.union(doc_index, cand_id)

                            conn.executemany(
                                "INSERT INTO lsh_buckets(band_id, band_hash, doc_index) VALUES (?, ?, ?)",
                                [(b_id, b_hash, doc_index) for b_id, b_hash in bands],
                            )

                    out_rec = {
                        "text": norm_text,
                        "labels": dict(rec.get("labels") or {}),
                        "source": {
                            **source_meta,
                            "dataset_id": dataset_id,
                            "record_id": record_id,
                            "exact_sha256": exact_sha,
                        },
                        "language_script": script,
                    }
                    conn.execute(
                        "INSERT INTO documents(doc_index, exact_sha256, dataset_id, record_id, language, script, token_count, sig_blob, record_json) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            doc_index,
                            exact_sha,
                            dataset_id,
                            record_id,
                            str(language) if language else None,
                            script,
                            token_count,
                            sig_blob,
                            json.dumps(out_rec, ensure_ascii=False, sort_keys=True),
                        ),
                    )
                    stats["exact_unique_records"] += 1
                    if doc_index % 1000 == 0:
                        conn.commit()
        conn.commit()

        # Group by Union-Find root for deterministic cluster provenance & group-aware splits.
        clusters: dict[int, list[int]] = defaultdict(list)
        for (doc_index,) in conn.execute("SELECT doc_index FROM documents ORDER BY doc_index"):
            clusters[uf.find(doc_index)].append(doc_index)

        prov_path = dest / "dedup_provenance.jsonl"
        prov_tmp = prov_path.with_name(prov_path.name + ".partial")
        split_names = ("train", "validation", "test") if split_mode == "pretraining" else ("all",)
        split_paths = {name: dest / f"{name}.jsonl" for name in split_names}
        split_tmps = {name: p.with_name(p.name + ".partial") for name, p in split_paths.items()}
        handles = {name: tmp.open("w", encoding="utf-8", newline="") for name, tmp in split_tmps.items()}

        try:
            with prov_tmp.open("w", encoding="utf-8", newline="") as prov_handle:
                for root_id in sorted(clusters):
                    members = sorted(clusters[root_id])
                    canonical_id = members[0]
                    member_meta: list[dict[str, Any]] = []
                    sources_in_cluster: set[str] = set()
                    canonical_record_json = ""
                    canonical_sha = ""

                    for m_id in members:
                        row = conn.execute(
                            "SELECT exact_sha256, dataset_id, record_id, record_json FROM documents WHERE doc_index = ?",
                            (m_id,),
                        ).fetchone()
                        sha, ds_id, rec_id, rec_json = row
                        sources_in_cluster.add(ds_id)
                        member_meta.append(
                            {
                                "dataset_id": ds_id,
                                "record_id": rec_id,
                                "match_type": "canonical" if m_id == canonical_id else "near_duplicate_minhash",
                            }
                        )
                        if m_id == canonical_id:
                            canonical_record_json = rec_json
                            canonical_sha = sha
                        for exact_dup in exact_dups_by_canonical.get(m_id, []):
                            sources_in_cluster.add(exact_dup["dataset_id"])
                            member_meta.append(exact_dup)

                    cluster_key = f"cluster:{canonical_sha}"
                    split_name = "all" if split_mode == "single_output" else _assign_cluster_split(cluster_key)

                    canonical_obj = json.loads(canonical_record_json)
                    canonical_obj["source"]["dedup_cluster_id"] = cluster_key
                    canonical_obj["source"]["dedup_cluster_size"] = len(member_meta)
                    canonical_obj["source"]["dedup_sources"] = sorted(sources_in_cluster)

                    handles[split_name].write(
                        json.dumps(canonical_obj, ensure_ascii=False, sort_keys=True) + "\n"
                    )
                    stats["kept_unique"] += 1
                    stats["split_counts"][split_name] += 1

                    if len(members) > 1:
                        stats["near_duplicate_clusters"] += 1
                        stats["near_duplicates_removed"] += len(members) - 1
                    if len(member_meta) > 1:
                        if len(sources_in_cluster) > 1:
                            stats["cross_source_duplicate_clusters"] += 1
                        prov_handle.write(
                            json.dumps(
                                {
                                    "cluster_id": cluster_key,
                                    "split": split_name,
                                    "canonical": {
                                        "dataset_id": canonical_obj["source"]["dataset_id"],
                                        "record_id": canonical_obj["source"]["record_id"],
                                        "exact_sha256": canonical_sha,
                                    },
                                    "cross_source": len(sources_in_cluster) > 1,
                                    "sources": sorted(sources_in_cluster),
                                    "members": member_meta,
                                },
                                ensure_ascii=False,
                                sort_keys=True,
                            )
                            + "\n"
                        )
        finally:
            for h in handles.values():
                h.close()

        os.replace(prov_tmp, prov_path)
        for name, tmp in split_tmps.items():
            os.replace(tmp, split_paths[name])
    finally:
        conn.close()

    output_hashes = {}
    for name in (tuple(stats["split_counts"].keys()) + ("dedup_provenance",)):
        p = dest / (f"{name}.jsonl" if name != "dedup_provenance" else "dedup_provenance.jsonl")
        digest = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        output_hashes[p.name] = digest.hexdigest()

    stats["output_sha256"] = output_hashes
    manifest_path = dest / "dedup_manifest.json"
    manifest_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    stats["manifest_path"] = str(manifest_path)
    return stats
