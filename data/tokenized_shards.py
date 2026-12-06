"""Streaming tokenized shard builder and immutable manifest generator for Invinox.

Reads prepared/deduplicated canonical JSONL streams, verifies tokenizer bounds
and vocabulary dtype (uint16 only when vocab_size <= 65535, else uint32), packs
token streams into fixed-length causal LM chunks (sequence_length + 1), writes
atomic memory-mappable binary shards + index files, supports checkpointed resume,
and emits an immutable ``tokenized_manifest.json`` with per-shard SHA-256 hashes.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
from tokenizers import Tokenizer


@dataclass(frozen=True)
class ShardBuilderConfig:
    sequence_length: int = 4096
    max_tokens_per_shard: int = 10_000_000
    cross_document_packing: bool = True
    pad_final_remainder: bool = False
    shuffle_seed: int = 42
    dataset_version: str = "invinox-shards-v1"
    checkpoint_every_docs: int = 1000

    def __post_init__(self) -> None:
        if self.sequence_length < 2:
            raise ValueError("sequence_length must be >= 2")
        if self.max_tokens_per_shard < self.sequence_length + 1:
            raise ValueError("max_tokens_per_shard must fit at least one chunk")
        if self.checkpoint_every_docs < 1:
            raise ValueError("checkpoint_every_docs must be >= 1")


def select_token_dtype(vocab_size: int) -> str:
    """Select binary token storage dtype only after verifying vocabulary bounds."""
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 1:
        raise ValueError("vocab_size must be a positive integer")
    if vocab_size <= 65535:
        return "uint16"
    return "uint32"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _config_hash(cfg: ShardBuilderConfig, tokenizer_sha256: str, source_manifest_hashes: dict[str, str]) -> str:
    payload = {
        "config": asdict(cfg),
        "tokenizer_sha256": tokenizer_sha256,
        "source_manifest_hashes": dict(sorted(source_manifest_hashes.items())),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _encode_document(tokenizer: Tokenizer, text: str, bos_id: int, eos_id: int) -> list[int]:
    encoded = tokenizer.encode(text, add_special_tokens=False).ids
    return [bos_id] + list(encoded) + [eos_id]


def _write_binary_shard(
    shard_path: Path,
    idx_path: Path,
    chunks: list[list[int]],
    dtype_str: str,
    meta: dict[str, Any],
) -> dict[str, Any]:
    arr = np.asarray(chunks, dtype=np.dtype(dtype_str))
    tmp_bin = shard_path.with_name(shard_path.name + ".partial")
    tmp_idx = idx_path.with_name(idx_path.name + ".partial")
    try:
        with tmp_bin.open("wb") as handle:
            arr.tofile(handle)
        sha256 = _sha256_file(tmp_bin)
        byte_size = tmp_bin.stat().st_size
        shard_entry = {
            **meta,
            "path": shard_path.name,
            "idx_path": idx_path.name,
            "num_sequences": int(arr.shape[0]),
            "num_tokens": int(arr.size),
            "dtype": dtype_str,
            "byte_size": byte_size,
            "sha256": sha256,
        }
        tmp_idx.write_text(json.dumps(shard_entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_bin, shard_path)
        os.replace(tmp_idx, idx_path)
    except Exception:
        tmp_bin.unlink(missing_ok=True)
        tmp_idx.unlink(missing_ok=True)
        raise
    return shard_entry


def build_tokenized_shards(
    split_inputs: dict[str, str | Path],
    output_dir: str | Path,
    tokenizer: Tokenizer,
    *,
    tokenizer_version: str,
    tokenizer_sha256: str,
    source_manifest_hashes: dict[str, str],
    config: ShardBuilderConfig | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Stream split JSONL files into packed binary shards and an immutable manifest."""
    cfg = config or ShardBuilderConfig()
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "tokenized_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(
            f"Immutable tokenized_manifest.json already exists in {dest}; refusing overwrite"
        )

    vocab_size = tokenizer.get_vocab_size()
    dtype_str = select_token_dtype(vocab_size)
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    pad_id = tokenizer.token_to_id("<pad>")
    if bos_id is None or eos_id is None or pad_id is None:
        raise RuntimeError("Tokenizer must define <bos>, <eos>, and <pad> tokens")

    chunk_length = cfg.sequence_length + 1
    max_chunks_per_shard = max(1, cfg.max_tokens_per_shard // chunk_length)
    proc_hash = _config_hash(cfg, tokenizer_sha256, source_manifest_hashes)
    ckpt_path = dest / ".shard_builder_checkpoint.json"

    checkpoint: dict[str, Any] = {}
    if resume and ckpt_path.is_file():
        checkpoint = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if checkpoint.get("processing_config_hash") != proc_hash:
            raise ValueError("Checkpoint processing_config_hash does not match current run config")

    completed_splits: dict[str, Any] = dict(checkpoint.get("completed_splits") or {})
    all_shards: list[dict[str, Any]] = list(checkpoint.get("shards") or [])
    overall_lang_counts: Counter[str] = Counter(checkpoint.get("language_distribution") or {})
    overall_source_ids: set[str] = set(checkpoint.get("source_dataset_ids") or [])
    dropped_tokens_by_split: dict[str, int] = dict(checkpoint.get("dropped_tokens_by_split") or {})
    padded_tokens_by_split: dict[str, int] = dict(checkpoint.get("padded_tokens_by_split") or {})

    for split_name in sorted(split_inputs):
        if split_name in completed_splits:
            continue
        input_file = Path(split_inputs[split_name])
        if not input_file.is_file():
            raise FileNotFoundError(input_file)

        # Deterministic line-order permutation without loading full texts into RAM.
        line_offsets: list[int] = []
        with input_file.open("rb") as fb:
            offset = 0
            while True:
                raw_line = fb.readline()
                if not raw_line:
                    break
                if raw_line.strip():
                    line_offsets.append(offset)
                offset += len(raw_line)

        rng = random.Random(f"{cfg.shuffle_seed}:{split_name}")
        if split_name == "train":
            rng.shuffle(line_offsets)

        token_buffer: list[int] = []
        pending_chunks: list[list[int]] = []
        shard_langs: Counter[str] = Counter()
        shard_sources: set[str] = set()
        split_docs = 0
        split_tokens = 0
        split_sequences = 0
        split_dropped = 0
        split_padded = 0
        shard_idx = 0

        def _flush_shard() -> None:
            nonlocal shard_idx, pending_chunks, shard_langs, shard_sources
            if not pending_chunks:
                return
            s_path = dest / f"{split_name}-{shard_idx:05d}.bin"
            i_path = dest / f"{split_name}-{shard_idx:05d}.idx"
            entry = _write_binary_shard(
                s_path,
                i_path,
                pending_chunks,
                dtype_str,
                {
                    "split": split_name,
                    "shard_index": shard_idx,
                    "sequence_length": cfg.sequence_length,
                    "chunk_length": chunk_length,
                    "language_counts": dict(sorted(shard_langs.items())),
                    "source_dataset_ids": sorted(shard_sources),
                },
            )
            all_shards.append(entry)
            shard_idx += 1
            pending_chunks = []
            shard_langs = Counter()
            shard_sources = set()

        with input_file.open("rb") as fb:
            for off in line_offsets:
                fb.seek(off)
                rec = json.loads(fb.readline().decode("utf-8"))
                text = rec.get("text", "")
                if not isinstance(text, str) or not text.strip():
                    continue
                src_meta = rec.get("source") or {}
                ds_id = str(src_meta.get("dataset_id") or "unknown")
                lang = str(src_meta.get("detected_language") or src_meta.get("language") or "unknown")
                doc_tokens = _encode_document(tokenizer, text, bos_id, eos_id)
                if any(tid < 0 or tid >= vocab_size for tid in doc_tokens):
                    raise ValueError("Tokenizer produced token ID outside vocabulary bounds")

                split_docs += 1
                overall_lang_counts[lang] += len(doc_tokens)
                overall_source_ids.add(ds_id)
                shard_langs[lang] += len(doc_tokens)
                shard_sources.add(ds_id)

                if cfg.cross_document_packing:
                    token_buffer.extend(doc_tokens)
                    while len(token_buffer) >= chunk_length:
                        chunk = token_buffer[:chunk_length]
                        token_buffer = token_buffer[chunk_length:]
                        pending_chunks.append(chunk)
                        split_sequences += 1
                        split_tokens += chunk_length
                        if len(pending_chunks) >= max_chunks_per_shard:
                            _flush_shard()
                else:
                    if len(doc_tokens) >= chunk_length:
                        chunk = doc_tokens[:chunk_length]
                        split_dropped += len(doc_tokens) - chunk_length
                    else:
                        pad_len = chunk_length - len(doc_tokens)
                        chunk = doc_tokens + [pad_id] * pad_len
                        split_padded += pad_len
                    pending_chunks.append(chunk)
                    split_sequences += 1
                    split_tokens += chunk_length
                    if len(pending_chunks) >= max_chunks_per_shard:
                        _flush_shard()

        if cfg.cross_document_packing and token_buffer:
            if cfg.pad_final_remainder:
                pad_len = chunk_length - len(token_buffer)
                pending_chunks.append(token_buffer + [pad_id] * pad_len)
                split_sequences += 1
                split_tokens += chunk_length
                split_padded += pad_len
            else:
                split_dropped += len(token_buffer)

        _flush_shard()

        completed_splits[split_name] = {
            "documents": split_docs,
            "sequences": split_sequences,
            "tokens_stored": split_tokens,
            "dropped_tokens": split_dropped,
            "padded_tokens": split_padded,
        }
        dropped_tokens_by_split[split_name] = split_dropped
        padded_tokens_by_split[split_name] = split_padded

        ckpt_tmp = ckpt_path.with_name(ckpt_path.name + ".partial")
        ckpt_tmp.write_text(
            json.dumps(
                {
                    "processing_config_hash": proc_hash,
                    "completed_splits": completed_splits,
                    "shards": all_shards,
                    "language_distribution": dict(overall_lang_counts),
                    "source_dataset_ids": sorted(overall_source_ids),
                    "dropped_tokens_by_split": dropped_tokens_by_split,
                    "padded_tokens_by_split": padded_tokens_by_split,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        os.replace(ckpt_tmp, ckpt_path)

    manifest = {
        "schema_version": 1,
        "dataset_version": cfg.dataset_version,
        "tokenizer_version": tokenizer_version,
        "tokenizer_sha256": tokenizer_sha256,
        "vocab_size": vocab_size,
        "special_token_ids": {
            "bos": bos_id,
            "eos": eos_id,
            "pad": pad_id,
        },
        "source_dataset_ids": sorted(overall_source_ids),
        "source_manifest_hashes": dict(sorted(source_manifest_hashes.items())),
        "processing_config_hash": proc_hash,
        "sequence_length": cfg.sequence_length,
        "chunk_length": chunk_length,
        "cross_document_packing": cfg.cross_document_packing,
        "dtype": dtype_str,
        "splits": completed_splits,
        "dropped_tokens_by_split": dropped_tokens_by_split,
        "padded_tokens_by_split": padded_tokens_by_split,
        "language_distribution": dict(sorted(overall_lang_counts.items())),
        "total_tokens": sum(s["tokens_stored"] for s in completed_splits.values()),
        "total_documents": sum(s["documents"] for s in completed_splits.values()),
        "total_sequences": sum(s["sequences"] for s in completed_splits.values()),
        "shards": all_shards,
        "immutable": True,
    }
    tmp_manifest = manifest_path.with_name(manifest_path.name + ".partial")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    ckpt_path.unlink(missing_ok=True)
    return manifest


def verify_tokenized_manifest(
    manifest_path: str | Path,
    *,
    expected_tokenizer_sha256: str | None = None,
    expected_sequence_length: int | None = None,
    expected_vocab_size: int | None = None,
) -> dict[str, Any]:
    """Verify tokenized manifest integrity and every shard's SHA-256 and byte size."""
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise FileNotFoundError(mpath)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported tokenized manifest schema_version")
    if expected_tokenizer_sha256 and manifest.get("tokenizer_sha256") != expected_tokenizer_sha256:
        raise ValueError("Tokenized manifest tokenizer_sha256 mismatch")
    if expected_sequence_length is not None and manifest.get("sequence_length") != expected_sequence_length:
        raise ValueError("Tokenized manifest sequence_length mismatch")
    if expected_vocab_size is not None and int(manifest.get("vocab_size", 0)) > expected_vocab_size:
        raise ValueError("Tokenized manifest vocab_size exceeds model config vocab_size")

    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("Tokenized manifest contains no shards")

    base_dir = mpath.parent
    for shard in shards:
        sfile = base_dir / shard["path"]
        if not sfile.is_file():
            raise FileNotFoundError(sfile)
        if sfile.stat().st_size != shard["byte_size"]:
            raise ValueError(f"Shard byte_size mismatch for {sfile.name}")
        if _sha256_file(sfile) != shard["sha256"]:
            raise ValueError(f"Shard SHA-256 mismatch for {sfile.name}")
    return manifest
