"""Registry-gated entry point for local raw-source readers."""
import argparse
import json
from pathlib import Path

from data.acquisition_manifest import verify_manifest_for_input
from data.raw_readers import (
    iter_uci_sms_tsv,
    iter_wikipedia_xml,
    write_canonical_jsonl,
)
from data.registry import require_ingestion_authorized


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Convert an already acquired and ingestion-authorised local source "
            "file into Invinox canonical JSONL. This command never downloads data."
        )
    )
    parser.add_argument(
        "--dataset-id",
        required=True,
        choices=["uci-sms-spam", "wikipedia-dumps"],
    )
    parser.add_argument("--input", required=True, help="Path to the already acquired local source file")
    parser.add_argument("--manifest", required=True, help="Local copy of the approved acquisition manifest")
    parser.add_argument("--output", required=True, help="New canonical JSONL output path")
    parser.add_argument("--wiki-code", help="Required for Wikipedia, e.g. enwiki or hiwiki")
    parser.add_argument("--include-non-main-namespace", action="store_true")
    parser.add_argument("--include-redirects", action="store_true")
    parser.add_argument("--max-pages", type=int)
    args = parser.parse_args()

    # Fail closed before checking or opening the local input file.
    item = require_ingestion_authorized(args.dataset_id)
    if not item.get("source_version_pin"):
        raise PermissionError("Dataset has no immutable source version pin")

    verified_file = verify_manifest_for_input(args.manifest, args.input, item)
    metadata = {
        "version": item["source_version_pin"],
        "license_id": item["license_id"],
        "source_url": item["source_url"],
        "terms_url": item.get("terms_url"),
    }

    if args.dataset_id == "uci-sms-spam":
        if (
            args.wiki_code
            or args.include_non_main_namespace
            or args.include_redirects
            or args.max_pages is not None
        ):
            parser.error("Wikipedia-only options cannot be used with uci-sms-spam")
        records = iter_uci_sms_tsv(args.input, metadata)
    else:
        if not args.wiki_code:
            parser.error("--wiki-code is required for wikipedia-dumps")
        records = iter_wikipedia_xml(
            args.input,
            metadata,
            wiki_code=args.wiki_code,
            include_non_main_namespace=args.include_non_main_namespace,
            include_redirects=args.include_redirects,
            max_pages=args.max_pages,
        )

    count = write_canonical_jsonl(records, args.output)
    print(
        json.dumps(
            {
                "dataset_id": args.dataset_id,
                "source_version": metadata["version"],
                "records_written": count,
                "verified_input": verified_file,
                "output": str(Path(args.output)),
                "network_access": False,
                "approval_note": (
                    "The ingestion gate was checked before the input was opened. "
                    "This command does not approve training."
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
