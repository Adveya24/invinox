"""Streaming tokenized shard builder and immutable manifest generator for Invinox.

Reads prepared/deduplicated canonical JSONL streams, verifies tokenizer bounds
and vocabulary dtype (uint16 only when vocab_size <= 65535, else uint32), packs
token streams into fixed-length causal LM chunks (sequence_length + 1), writes
atomic memory-mappable binary shards + index files, supports checkpointed resume,
and emits an immutable ``tokenized_manifest.json`` with per-shard SHA-256 hashes.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from typing import Any, Iterator

import numpy as np
from tokenizers import Tokenizer


@dataclass(frozen=True)
class ShardBuilderConfig:
    sequence_length: int = 4096
    max_tokens_per_shard: int = 10_000_000
    cross_document_packing: bool = True
    pad_final_remainder: bool = False
    shuffle_seed: int = 42
    shuffle_buckets: int = 32
    shuffle_buffer_docs: int = 4096
    dataset_version: str = "invinox-shards-v1"
    checkpoint_every_docs: int = 1000

    def __post_init__(self) -> None:
        if self.sequence_length < 2:
            raise ValueError("sequence_length must be >= 2")
        if self.max_tokens_per_shard < self.sequence_length + 1:
            raise ValueError("max_tokens_per_shard must fit at least one chunk")
        if self.shuffle_buckets < 1 or self.shuffle_buckets > 256:
            raise ValueError("shuffle_buckets must be in [1, 256]")
        if self.shuffle_buffer_docs < 1:
            raise ValueError("shuffle_buffer_docs must be >= 1")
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


def _partition_split_to_disk_buckets(
    input_file: Path,
    bucket_dir: Path,
    *,
    split_name: str,
    num_buckets: int,
    seed: int,
) -> dict[str, Any]:
    """Stream ``input_file`` once into ``num_buckets`` disk partitions in O(1) RAM."""
    input_sha = _sha256_file(input_file)
    meta_path = bucket_dir / "partition_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("input_sha256") == input_sha
            and meta.get("num_buckets") == num_buckets
            and meta.get("seed") == seed
        ):
            return meta

    if bucket_dir.exists():
        shutil.rmtree(bucket_dir)
    bucket_dir.mkdir(parents=True, exist_ok=True)

    handles = [
        (bucket_dir / f"bucket_{b:04d}.jsonl").open("w", encoding="utf-8", newline="")
        for b in range(num_buckets)
    ]
    total_lines = 0
    try:
        with input_file.open("r", encoding="utf-8", errors="replace") as src:
            for line in src:
                if not line.strip():
                    continue
                digest = hashlib.blake2b(
                    f"{seed}:{split_name}:{total_lines}".encode("utf-8"),
                    digest_size=8,
                ).digest()
                bucket_id = int.from_bytes(digest, "little") % num_buckets
                handles[bucket_id].write(line if line.endswith("\n") else line + "\n")
                total_lines += 1
    finally:
        for h in handles:
            h.close()

    meta = {
        "input_sha256": input_sha,
        "num_buckets": num_buckets,
        "seed": seed,
        "total_lines": total_lines,
    }
    tmp_meta = meta_path.with_name(meta_path.name + ".partial")
    tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return meta


def _iter_bounded_shuffled_bucket(
    bucket_file: Path,
    *,
    buffer_size: int,
    rng: random.Random,
) -> Iterator[str]:
    """Yield lines from one disk bucket using a fixed-capacity rolling shuffle buffer."""
    if not bucket_file.is_file():
        return
    buf: list[str] = []
    with bucket_file.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            if len(buf) < buffer_size:
                buf.append(line)
            else:
                pick = rng.randrange(len(buf))
                yield buf[pick]
                buf[pick] = line
    rng.shuffle(buf)
    for line in buf:
        yield line


def _consume_lang_tokens(
    lang_spans: deque[list[Any]],
    count: int,
    shard_langs: Counter[str],
    overall_langs: Counter[str],
) -> None:
    """Attribute exact token counts from packed ``lang_spans`` to the current shard."""
    remaining = count
    while remaining > 0 and lang_spans:
        head = lang_spans[0]
        seg_lang, seg_len = head[0], int(head[1])
        take = min(remaining, seg_len)
        if seg_lang is not None:
            shard_langs[seg_lang] += take
            overall_langs[seg_lang] += take
        remaining -= take
        if take == seg_len:
            lang_spans.popleft()
        else:
            head[1] = seg_len - take
    if remaining != 0:
        raise RuntimeError("Internal token/language span accounting mismatch")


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
    _bucket_hook: Any = None,
) -> dict[str, Any]:
    """Stream split JSONL files into packed binary shards and an immutable manifest.

    Uses disk-partitioned buckets + a fixed-capacity shuffle buffer for ``train``
    so memory remains bounded regardless of corpus size. Supports atomic shard
    writes and sub-split checkpointed resumption.
    """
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
    work_buckets_root = dest / ".shuffle_buckets"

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
    in_progress = dict(checkpoint.get("in_progress_split") or {})
    pending_ckpt_bin = dest / ".pending_chunks.bin"

    def _save_ckpt(in_progress_state: dict[str, Any] | None, pending_chunks_to_save: list[list[int]] | None = None) -> None:
        if pending_chunks_to_save:
            arr = np.asarray(pending_chunks_to_save, dtype=np.dtype(dtype_str))
            tmp_pending = pending_ckpt_bin.with_name(pending_ckpt_bin.name + ".partial")
            with tmp_pending.open("wb") as fh:
                arr.tofile(fh)
            os.replace(tmp_pending, pending_ckpt_bin)
        elif in_progress_state is None:
            pending_ckpt_bin.unlink(missing_ok=True)
        else:
            pending_ckpt_bin.unlink(missing_ok=True)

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
                    "in_progress_split": in_progress_state,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        os.replace(ckpt_tmp, ckpt_path)

    for split_name in sorted(split_inputs):
        if split_name in completed_splits:
            continue
        input_file = Path(split_inputs[split_name])
        if not input_file.is_file():
            raise FileNotFoundError(input_file)

        resuming_this = in_progress.get("split_name") == split_name
        token_buffer: list[int] = list(in_progress.get("token_buffer") or []) if resuming_this else []
        lang_spans: deque[list[Any]] = deque(
            [list(x) for x in (in_progress.get("lang_spans") or [])] if resuming_this else []
        )
        pending_chunks: list[list[int]] = []
        if resuming_this and int(in_progress.get("pending_num_sequences", 0)) > 0 and pending_ckpt_bin.is_file():
            n_seq = int(in_progress["pending_num_sequences"])
            pending_arr = np.fromfile(pending_ckpt_bin, dtype=np.dtype(dtype_str)).reshape(n_seq, chunk_length)
            pending_chunks = pending_arr.tolist()
        shard_langs: Counter[str] = Counter(in_progress.get("shard_langs") or {}) if resuming_this else Counter()
        shard_sources: set[str] = set(in_progress.get("shard_sources") or []) if resuming_this else set()
        shard_padded = int(in_progress.get("shard_padded", 0)) if resuming_this else 0
        split_docs = int(in_progress.get("split_docs", 0)) if resuming_this else 0
        split_tokens = int(in_progress.get("split_tokens", 0)) if resuming_this else 0
        split_sequences = int(in_progress.get("split_sequences", 0)) if resuming_this else 0
        split_dropped = int(in_progress.get("split_dropped", 0)) if resuming_this else 0
        split_padded = int(in_progress.get("split_padded", 0)) if resuming_this else 0
        shard_idx = int(in_progress.get("shard_idx", 0)) if resuming_this else 0
        completed_units = int(in_progress.get("completed_units", 0)) if resuming_this else 0

        def _flush_shard() -> None:
            nonlocal shard_idx, pending_chunks, shard_langs, shard_sources, shard_padded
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
                    "padded_tokens": shard_padded,
                    "language_counts": dict(sorted(shard_langs.items())),
                    "source_dataset_ids": sorted(shard_sources),
                },
            )
            all_shards.append(entry)
            shard_idx += 1
            pending_chunks = []
            shard_langs = Counter()
            shard_sources = set()
            shard_padded = 0

        def _process_raw_line(raw_line: str) -> None:
            nonlocal split_docs, split_tokens, split_sequences, split_dropped, split_padded, shard_padded
            rec = json.loads(raw_line)
            text = rec.get("text", "")
            if not isinstance(text, str) or not text.strip():
                return
            src_meta = rec.get("source") or {}
            ds_id = str(src_meta.get("dataset_id") or "unknown")
            lang = str(src_meta.get("detected_language") or src_meta.get("language") or "unknown")
            doc_tokens = _encode_document(tokenizer, text, bos_id, eos_id)
            if any(tid < 0 or tid >= vocab_size for tid in doc_tokens):
                raise ValueError("Tokenizer produced token ID outside vocabulary bounds")

            split_docs += 1
            overall_source_ids.add(ds_id)

            if cfg.cross_document_packing:
                token_buffer.extend(doc_tokens)
                lang_spans.append([lang, len(doc_tokens)])
                shard_sources.add(ds_id)
                while len(token_buffer) >= chunk_length:
                    chunk = token_buffer[:chunk_length]
                    del token_buffer[:chunk_length]
                    _consume_lang_tokens(lang_spans, chunk_length, shard_langs, overall_lang_counts)
                    pending_chunks.append(chunk)
                    split_sequences += 1
                    split_tokens += chunk_length
                    if len(pending_chunks) >= max_chunks_per_shard:
                        _flush_shard()
            else:
                shard_sources.add(ds_id)
                if len(doc_tokens) >= chunk_length:
                    chunk = doc_tokens[:chunk_length]
                    split_dropped += len(doc_tokens) - chunk_length
                    shard_langs[lang] += chunk_length
                    overall_lang_counts[lang] += chunk_length
                else:
                    pad_len = chunk_length - len(doc_tokens)
                    chunk = doc_tokens + [pad_id] * pad_len
                    shard_langs[lang] += len(doc_tokens)
                    overall_lang_counts[lang] += len(doc_tokens)
                    split_padded += pad_len
                    shard_padded += pad_len
                pending_chunks.append(chunk)
                split_sequences += 1
                split_tokens += chunk_length
                if len(pending_chunks) >= max_chunks_per_shard:
                    _flush_shard()

        if split_name == "train":
            bucket_dir = work_buckets_root / split_name
            _partition_split_to_disk_buckets(
                input_file,
                bucket_dir,
                split_name=split_name,
                num_buckets=cfg.shuffle_buckets,
                seed=cfg.shuffle_seed,
            )
            bucket_order = list(range(cfg.shuffle_buckets))
            random.Random(f"{cfg.shuffle_seed}:{split_name}:order").shuffle(bucket_order)

            for unit_idx, bucket_id in enumerate(bucket_order):
                if unit_idx < completed_units:
                    continue
                bucket_rng = random.Random(f"{cfg.shuffle_seed}:{split_name}:bucket:{bucket_id}")
                for line in _iter_bounded_shuffled_bucket(
                    bucket_dir / f"bucket_{bucket_id:04d}.jsonl",
                    buffer_size=cfg.shuffle_buffer_docs,
                    rng=bucket_rng,
                ):
                    _process_raw_line(line)

                completed_units = unit_idx + 1
                _save_ckpt(
                    {
                        "split_name": split_name,
                        "completed_units": completed_units,
                        "token_buffer": token_buffer,
                        "lang_spans": list(lang_spans),
                        "pending_num_sequences": len(pending_chunks),
                        "shard_langs": dict(shard_langs),
                        "shard_sources": sorted(shard_sources),
                        "shard_padded": shard_padded,
                        "split_docs": split_docs,
                        "split_tokens": split_tokens,
                        "split_sequences": split_sequences,
                        "split_dropped": split_dropped,
                        "split_padded": split_padded,
                        "shard_idx": shard_idx,
                    },
                    pending_chunks,
                )
                if _bucket_hook is not None:
                    _bucket_hook(split_name, unit_idx)
        else:
            with input_file.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    _process_raw_line(line)

        if cfg.cross_document_packing and token_buffer:
            if cfg.pad_final_remainder:
                real_len = len(token_buffer)
                pad_len = chunk_length - real_len
                _consume_lang_tokens(lang_spans, real_len, shard_langs, overall_lang_counts)
                pending_chunks.append(token_buffer + [pad_id] * pad_len)
                split_sequences += 1
                split_tokens += chunk_length
                split_padded += pad_len
                shard_padded += pad_len
            else:
                split_dropped += len(token_buffer)
            token_buffer.clear()
            lang_spans.clear()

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
        in_progress = {}
        _save_ckpt(None)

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
    pending_ckpt_bin.unlink(missing_ok=True)
    if work_buckets_root.exists():
        shutil.rmtree(work_buckets_root)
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
