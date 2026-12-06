"""Registry-gated entry point for rendering raw Wikipedia canonical JSONL."""
import argparse
import json

from data.registry import require_ingestion_authorized
from data.wikipedia_renderer import render_wikipedia_jsonl


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Transform raw_wikitext Wikipedia canonical JSONL into training-ready "
            "rendered_plain_text canonical JSONL. Requires ingestion authorisation."
        )
    )
    parser.add_argument("--input", required=True, help="Input raw_wikitext canonical JSONL")
    parser.add_argument("--output", required=True, help="New output path for rendered canonical JSONL")
    parser.add_argument("--min-chars", type=int, default=40)
    args = parser.parse_args()

    # Fail closed before touching any local files.
    item = require_ingestion_authorized("wikipedia-dumps")
    if not item.get("source_version_pin"):
        raise PermissionError("Dataset has no immutable source version pin")

    stats = render_wikipedia_jsonl(
        input_path=args.input,
        output_path=args.output,
        min_chars=args.min_chars,
        source_version=item["source_version_pin"],
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
