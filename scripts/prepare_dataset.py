import argparse
import json

from data.preparation import prepare_normalized_jsonl
from data.registry import require_ingestion_authorized


def main():
    parser = argparse.ArgumentParser(
        description="Prepare an already acquired, canonical Invinox JSONL dataset locally."
    )
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--purpose", choices=["pretraining", "classification"], required=True)
    parser.add_argument("--input", required=True, help="Local canonical JSONL file; no URL support")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-chars", type=int)
    parser.add_argument("--max-chars", type=int, default=1_000_000)
    args = parser.parse_args()

    # Fail closed: do not read any input until all recorded ingestion gates pass.
    item = require_ingestion_authorized(args.dataset_id)
    if not item.get("source_version_pin"):
        raise PermissionError("Dataset has no immutable source version pin")

    result = prepare_normalized_jsonl(
        input_path=args.input,
        output_dir=args.output_dir,
        dataset_id=args.dataset_id,
        purpose=args.purpose,
        source_version=item["source_version_pin"],
        min_chars=args.min_chars,
        max_chars=args.max_chars,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
