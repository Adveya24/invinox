"""Registry-gated tokenizer training CLI for Invinox."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.registry import require_approved_dataset
from tokenizer.build import SPECIAL_TOKENS, save_tokenizer_artifact, train_bpe
from tokenizer.evaluate import evaluate_tokenizer


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_corpus(paths):
    for path in paths:
        file_path = Path(path)

        if not file_path.is_file():
            raise FileNotFoundError(file_path)

        with file_path.open(
            "r", encoding="utf-8", errors="replace"
        ) as file:
            for line in file:
                raw = line.rstrip("\r\n")
                if not raw.strip():
                    continue
                if file_path.suffix.lower() == ".jsonl":
                    obj = json.loads(raw)
                    text = obj.get("text", "")
                    if isinstance(text, str) and text.strip():
                        yield text
                else:
                    yield raw


def _verify_approved_manifest(manifest_path: Path) -> tuple[list[str], dict[str, str], list[Path]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    datasets = manifest.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise PermissionError("Tokenizer training manifest must list at least one approved dataset")

    dataset_ids: list[str] = []
    manifest_hashes: dict[str, str] = {}
    corpus_paths: list[Path] = []
    for entry in datasets:
        ds_id = entry.get("dataset_id")
        if not ds_id:
            raise PermissionError("Tokenizer manifest entry missing dataset_id")
        approved = require_approved_dataset(ds_id)
        if entry.get("ingestion_manifest_sha256") != approved["ingestion_manifest_sha256"]:
            raise PermissionError(f"Ingestion manifest SHA-256 mismatch for approved dataset '{ds_id}'")
        corpus_file = Path(entry.get("corpus_path", ""))
        if not corpus_file.is_file():
            raise FileNotFoundError(corpus_file)
        actual_sha = _sha256_file(corpus_file)
        if actual_sha != entry.get("corpus_sha256"):
            raise PermissionError(f"Corpus file SHA-256 mismatch for '{corpus_file}'")
        dataset_ids.append(ds_id)
        manifest_hashes[ds_id] = actual_sha
        corpus_paths.append(corpus_file)

    return dataset_ids, manifest_hashes, corpus_paths


def main():
    parser = argparse.ArgumentParser(
        description="Train an Invinox byte-level BPE tokenizer from approved manifests or explicit synthetic fixtures."
    )
    parser.add_argument("--approved-manifest", help="Path to approved corpus manifest JSON (required for production)")
    parser.add_argument("--input", nargs="+", help="Synthetic text/JSONL files (only with --synthetic-fixture)")
    parser.add_argument("--synthetic-fixture", action="store_true", help="Allow training on synthetic test fixtures only")
    parser.add_argument("--output", default="artifacts/tokenizer")
    parser.add_argument("--vocab-size", type=int, default=50000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--version", default="invinox-bpe-v1")
    args = parser.parse_args()

    if args.vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError("Vocabulary too small for byte-level BPE")

    if args.synthetic_fixture:
        if not args.input:
            parser.error("--input is required when using --synthetic-fixture")
        dataset_ids = ["synthetic-fixture"]
        corpus_paths = [Path(p) for p in args.input]
        manifest_hashes = {p.name: _sha256_file(p) for p in corpus_paths}
    else:
        if not args.approved_manifest:
            raise PermissionError(
                "Tokenizer training requires --approved-manifest verified against configs/dataset_registry.json "
                "(or pass --synthetic-fixture for non-production mechanics testing)."
            )
        dataset_ids, manifest_hashes, corpus_paths = _verify_approved_manifest(Path(args.approved_manifest))

    tokenizer = train_bpe(
        read_corpus(corpus_paths),
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    metadata = save_tokenizer_artifact(
        tokenizer,
        args.output,
        target_vocab_size=args.vocab_size,
        source_manifest_hashes=manifest_hashes,
        approved_dataset_ids=dataset_ids,
        immutable_version=args.version,
        allow_overwrite=False,
    )
    eval_report = evaluate_tokenizer(tokenizer)
    eval_path = Path(args.output) / "tokenizer_eval_report.json"
    eval_path.write_text(json.dumps(eval_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\nIN VINOX TOKENIZER TRAINED")
    print("Vocabulary:", metadata["actual_vocab_size"])
    print("Tokenizer SHA-256:", metadata["tokenizer_sha256"])
    print("Saved to:", args.output)


if __name__ == "__main__":
    main()
