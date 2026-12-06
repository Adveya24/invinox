"""Registry-gated CLI for building packed binary token shards."""
import argparse
import hashlib
import json
from pathlib import Path

from data.registry import require_approved_dataset
from data.tokenized_shards import ShardBuilderConfig, build_tokenized_shards
from tokenizer.build import verify_tokenizer_artifact


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Build packed binary token shards from approved prepared splits."
    )
    parser.add_argument("--dataset-ids", nargs="+", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--max-tokens-per-shard", type=int, default=10_000_000)
    parser.add_argument("--no-cross-doc-packing", action="store_true")
    parser.add_argument("--pad-remainder", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle-buckets", type=int, default=32)
    parser.add_argument("--shuffle-buffer-docs", type=int, default=4096)
    args = parser.parse_args()

    source_hashes = {}
    for ds_id in args.dataset_ids:
        approved = require_approved_dataset(ds_id)
        source_hashes[ds_id] = approved["ingestion_manifest_sha256"]

    tokenizer, tok_meta = verify_tokenizer_artifact(args.tokenizer_dir)
    split_inputs = {
        "train": args.train,
        "validation": args.validation,
        "test": args.test,
    }
    for name, path in split_inputs.items():
        source_hashes[f"input:{name}"] = _sha256_file(Path(path))

    cfg = ShardBuilderConfig(
        sequence_length=args.sequence_length,
        max_tokens_per_shard=args.max_tokens_per_shard,
        cross_document_packing=not args.no_cross_doc_packing,
        pad_final_remainder=args.pad_remainder,
        shuffle_seed=args.seed,
        shuffle_buckets=args.shuffle_buckets,
        shuffle_buffer_docs=args.shuffle_buffer_docs,
    )
    manifest = build_tokenized_shards(
        split_inputs,
        args.output_dir,
        tokenizer,
        tokenizer_version=tok_meta["version"],
        tokenizer_sha256=tok_meta["tokenizer_sha256"],
        source_manifest_hashes=source_hashes,
        config=cfg,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
