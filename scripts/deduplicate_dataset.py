"""Registry-gated CLI for disk-backed exact and MinHash+LSH near deduplication."""
import argparse
import json

from data.deduplication import DedupConfig, deduplicate_jsonl_streams
from data.registry import require_ingestion_authorized


def main():
    parser = argparse.ArgumentParser(
        description="Run disk-backed exact and MinHash+LSH near deduplication on canonical JSONL."
    )
    parser.add_argument("--dataset-id", nargs="+", required=True, help="One or more authorized dataset IDs")
    parser.add_argument("--input", nargs="+", required=True, help="Input canonical JSONL files")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shingle-size", type=int, default=4)
    parser.add_argument("--num-perm", type=int, default=128)
    parser.add_argument("--num-bands", type=int, default=16)
    parser.add_argument("--jaccard-threshold", type=float, default=0.70)
    parser.add_argument("--min-tokens", type=int, default=12)
    args = parser.parse_args()

    for ds_id in args.dataset_id:
        require_ingestion_authorized(ds_id)

    cfg = DedupConfig(
        shingle_size=args.shingle_size,
        num_perm=args.num_perm,
        num_bands=args.num_bands,
        jaccard_threshold=args.jaccard_threshold,
        min_tokens_for_near_dedup=args.min_tokens,
    )
    stats = deduplicate_jsonl_streams(args.input, args.output_dir, config=cfg)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
