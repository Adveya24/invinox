"""Byte-level BPE tokenizer builder and immutable artifact helpers for Invinox."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from tokenizers import (
    Tokenizer,
    models,
    trainers,
    pre_tokenizers,
    decoders,
    processors,
)

SPECIAL_TOKENS = [
    "<unk>",
    "<pad>",
    "<bos>",
    "<eos>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool|>",
]


def train_bpe(text_iterator: Iterable[str], vocab_size: int = 50000, min_frequency: int = 2) -> Tokenizer:
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError("Vocabulary too small for byte-level BPE")
    if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 1:
        raise ValueError("min_frequency must be a positive integer")

    tokenizer = Tokenizer(
        models.BPE(unk_token="<unk>")
    )

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=True
    )

    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    tokenizer.train_from_iterator(
        text_iterator,
        trainer=trainer
    )

    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")

    if bos_id is None or eos_id is None:
        raise RuntimeError("Missing BOS/EOS special tokens")

    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        pair="<bos> $A <eos> $B:1 <eos>:1",
        special_tokens=[
            ("<bos>", bos_id),
            ("<eos>", eos_id),
        ],
    )

    return tokenizer


def compute_tokenizer_sha256(tokenizer_json_path: str | Path) -> str:
    """Compute SHA-256 of a saved HuggingFace ``tokenizer.json`` file."""
    path = Path(tokenizer_json_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_tokenizer_artifact(
    tokenizer: Tokenizer,
    output_dir: str | Path,
    *,
    target_vocab_size: int,
    source_manifest_hashes: dict[str, str] | None = None,
    approved_dataset_ids: list[str] | None = None,
    immutable_version: str = "invinox-bpe-v1",
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Atomically save tokenizer + immutable provenance metadata."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok_path = out / "tokenizer.json"
    cfg_path = out / "tokenizer_config.json"

    if not allow_overwrite and (tok_path.exists() or cfg_path.exists()):
        raise FileExistsError(
            f"Tokenizer artifact already exists in {out}; refusing to overwrite immutable tokenizer"
        )

    tmp_tok = out / "tokenizer.json.partial"
    tmp_cfg = out / "tokenizer_config.json.partial"
    try:
        tokenizer.save(str(tmp_tok))
        tok_sha256 = compute_tokenizer_sha256(tmp_tok)
        actual_vocab = tokenizer.get_vocab_size()
        if actual_vocab > target_vocab_size:
            raise ValueError(
                f"Actual vocab size {actual_vocab} exceeds target_vocab_size {target_vocab_size}"
            )

        special_token_ids = {tok: tokenizer.token_to_id(tok) for tok in SPECIAL_TOKENS}
        if any(idx is None for idx in special_token_ids.values()):
            raise RuntimeError("One or more required special tokens missing from trained tokenizer")

        metadata = {
            "name": "Invinox Tokenizer",
            "version": immutable_version,
            "algorithm": "Byte-Level BPE",
            "target_vocab_size": target_vocab_size,
            "actual_vocab_size": actual_vocab,
            "tokenizer_sha256": tok_sha256,
            "special_tokens": SPECIAL_TOKENS,
            "special_token_ids": special_token_ids,
            "approved_dataset_ids": list(approved_dataset_ids or []),
            "source_manifest_hashes": dict(sorted((source_manifest_hashes or {}).items())),
            "immutable": True,
        }
        tmp_cfg.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_tok.replace(tok_path)
        tmp_cfg.replace(cfg_path)
    except Exception:
        tmp_tok.unlink(missing_ok=True)
        tmp_cfg.unlink(missing_ok=True)
        raise

    return metadata


def verify_tokenizer_artifact(
    tokenizer_dir: str | Path,
    *,
    expected_sha256: str | None = None,
    expected_vocab_size: int | None = None,
) -> tuple[Tokenizer, dict[str, Any]]:
    """Load and integrity-verify an existing Invinox tokenizer artifact."""
    base = Path(tokenizer_dir)
    tok_path = base / "tokenizer.json"
    cfg_path = base / "tokenizer_config.json"
    if not tok_path.is_file() or not cfg_path.is_file():
        raise FileNotFoundError(f"Tokenizer artifact incomplete in {base}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    actual_sha = compute_tokenizer_sha256(tok_path)
    recorded_sha = cfg.get("tokenizer_sha256")
    if not recorded_sha or actual_sha.lower() != str(recorded_sha).lower():
        raise ValueError("Tokenizer SHA-256 mismatch against tokenizer_config.json")
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        raise ValueError("Tokenizer SHA-256 does not match expected training config hash")

    tokenizer = Tokenizer.from_file(str(tok_path))
    actual_vocab = tokenizer.get_vocab_size()
    if expected_vocab_size is not None and actual_vocab > expected_vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size {actual_vocab} exceeds configured model vocab_size {expected_vocab_size}"
        )
    return tokenizer, cfg
