"""Memory-mapped PyTorch training DataLoader for Invinox tokenized shards.

Supports deterministic seeded shuffling, distributed rank-aware sampling,
multi-worker loading, exact causal LM target shifting, pad masking (-100),
split isolation, and resumable sampler state.
"""
from __future__ import annotations

from bisect import bisect_right
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from data.tokenized_shards import verify_tokenized_manifest


class MemmapTokenShardDataset(Dataset):
    """Memory-mapped dataset over a single verified split of ``tokenized_manifest.json``."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        *,
        model_config: dict[str, Any],
        expected_tokenizer_sha256: str | None = None,
        verify_hashes: bool = True,
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unsupported split {split!r}")
        self.manifest_path = Path(manifest_path)
        self.split = split
        expected_seq_len = int(model_config["max_sequence_length"])
        expected_vocab = int(model_config["vocab_size"])

        if verify_hashes:
            self.manifest = verify_tokenized_manifest(
                self.manifest_path,
                expected_tokenizer_sha256=expected_tokenizer_sha256,
                expected_sequence_length=expected_seq_len,
                expected_vocab_size=expected_vocab,
            )
        else:
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest.get("sequence_length") != expected_seq_len:
                raise ValueError("Tokenized manifest sequence_length mismatch")
            if int(self.manifest.get("vocab_size", 0)) > expected_vocab:
                raise ValueError("Tokenized manifest vocab_size exceeds model config vocab_size")

        self.sequence_length = int(self.manifest["sequence_length"])
        self.chunk_length = int(self.manifest["chunk_length"])
        if self.chunk_length != self.sequence_length + 1:
            raise ValueError(
                f"Expected chunk_length == sequence_length + 1 ({self.sequence_length + 1}), "
                f"found {self.chunk_length}"
            )
        self.dtype = np.dtype(self.manifest["dtype"])
        self.pad_token_id = int(self.manifest["special_token_ids"]["pad"])
        self.vocab_size = int(self.manifest["vocab_size"])

        base_dir = self.manifest_path.parent
        self.shard_entries = [
            s for s in self.manifest["shards"] if s["split"] == split and int(s["num_sequences"]) > 0
        ]
        if not self.shard_entries:
            raise ValueError(f"No shards found for split {split!r} in {self.manifest_path}")

        self.shard_paths = [base_dir / s["path"] for s in self.shard_entries]
        self.cumulative_counts: list[int] = []
        running = 0
        for s in self.shard_entries:
            running += int(s["num_sequences"])
            self.cumulative_counts.append(running)
        self.total_sequences = running
        # Lazy per-worker memmaps so multiprocessing DataLoader workers open safely.
        self._memmaps: list[np.memmap | None] = [None] * len(self.shard_paths)

    def __len__(self) -> int:
        return self.total_sequences

    def _get_memmap(self, shard_idx: int) -> np.memmap:
        mm = self._memmaps[shard_idx]
        if mm is None:
            num_seq = int(self.shard_entries[shard_idx]["num_sequences"])
            mm = np.memmap(
                self.shard_paths[shard_idx],
                dtype=self.dtype,
                mode="r",
                shape=(num_seq, self.chunk_length),
            )
            self._memmaps[shard_idx] = mm
        return mm

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0 or index >= self.total_sequences:
            raise IndexError(index)
        shard_idx = bisect_right(self.cumulative_counts, index)
        prev_end = self.cumulative_counts[shard_idx - 1] if shard_idx > 0 else 0
        local_idx = index - prev_end
        chunk = np.array(self._get_memmap(shard_idx)[local_idx], dtype=np.int64, copy=True)

        input_ids = torch.from_numpy(chunk[:-1])
        labels = torch.from_numpy(chunk[1:]).clone()
        attention_mask = (input_ids != self.pad_token_id).to(torch.long)
        # Never compute loss on padding tokens.
        labels[labels == self.pad_token_id] = -100
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }


class ResumableDistributedSampler(Sampler[int]):
    """Deterministic, rank-aware, resumable sampler over dataset indices."""

    def __init__(
        self,
        num_samples: int,
        *,
        shuffle: bool = True,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        drop_last: bool = True,
    ) -> None:
        if world_size < 1 or rank < 0 or rank >= world_size:
            raise ValueError("Invalid rank/world_size for sampler")
        self.num_samples = num_samples
        self.shuffle = shuffle
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.drop_last = drop_last
        self.epoch = 0
        self.sample_offset = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be >= 0")
        self.epoch = epoch
        self.sample_offset = 0

    def state_dict(self) -> dict[str, int]:
        return {
            "seed": self.seed,
            "epoch": self.epoch,
            "sample_offset": self.sample_offset,
            "rank": self.rank,
            "world_size": self.world_size,
        }

    def load_state_dict(self, state: dict[str, int]) -> None:
        saved_world = state.get("world_size")
        if saved_world is not None and int(saved_world) != self.world_size:
            raise ValueError(
                f"Sampler world_size mismatch: checkpoint has {saved_world}, current run has {self.world_size}"
            )
        saved_seed = state.get("seed")
        if saved_seed is not None and int(saved_seed) != self.seed:
            raise ValueError(
                f"Sampler seed mismatch: checkpoint has {saved_seed}, current run has {self.seed}"
            )
        epoch = int(state["epoch"])
        offset = int(state["sample_offset"])
        if epoch < 0 or offset < 0:
            raise ValueError("Sampler epoch and sample_offset must be non-negative")
        self.epoch = epoch
        self.sample_offset = offset

    def _ordered_indices_for_rank(self) -> list[int]:
        if self.shuffle:
            gen = torch.Generator()
            gen.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(self.num_samples, generator=gen).tolist()
        else:
            indices = list(range(self.num_samples))

        if self.world_size > 1:
            if self.drop_last:
                usable = (len(indices) // self.world_size) * self.world_size
                indices = indices[:usable]
            else:
                while len(indices) % self.world_size != 0:
                    indices.append(indices[len(indices) % max(1, len(indices))])
            indices = indices[self.rank::self.world_size]
        return indices

    def __iter__(self) -> Iterator[int]:
        indices = self._ordered_indices_for_rank()
        if self.sample_offset > 0:
            indices = indices[self.sample_offset:]
        return iter(indices)

    def __len__(self) -> int:
        total = self.num_samples
        if self.world_size > 1:
            if self.drop_last:
                per_rank = total // self.world_size
            else:
                per_rank = (total + self.world_size - 1) // self.world_size
        else:
            per_rank = total
        return max(0, per_rank - self.sample_offset)


def build_dataloader(
    manifest_path: str | Path,
    split: str,
    *,
    model_config: dict[str, Any],
    batch_size: int,
    expected_tokenizer_sha256: str | None = None,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
    num_workers: int = 0,
    shuffle: bool | None = None,
    pin_memory: bool = False,
    drop_last: bool = True,
    verify_hashes: bool = True,
) -> tuple[DataLoader, ResumableDistributedSampler, MemmapTokenShardDataset]:
    """Create a PyTorch DataLoader paired with its resumable rank-aware sampler."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    dataset = MemmapTokenShardDataset(
        manifest_path,
        split,
        model_config=model_config,
        expected_tokenizer_sha256=expected_tokenizer_sha256,
        verify_hashes=verify_hashes,
    )
    do_shuffle = (split == "train") if shuffle is None else shuffle
    sampler = ResumableDistributedSampler(
        len(dataset),
        shuffle=do_shuffle,
        seed=seed,
        rank=rank,
        world_size=world_size,
        drop_last=drop_last,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last if split == "train" else False,
        persistent_workers=num_workers > 0,
    )
    return loader, sampler, dataset
