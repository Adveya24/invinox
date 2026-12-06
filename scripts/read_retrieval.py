"""Registry-gated CLI for local structured retrieval datasets."""
import argparse
import json
from pathlib import Path

from data.acquisition_manifest import verify_manifest_for_input
from data.registry import require_ingestion_authorized
from data.retrieval_readers import (
    iter_cisa_kev_records,
    iter_data_gov_in_records,
    iter_nist_nvd_records,
    iter_world_bank_records,
    write_retrieval_jsonl,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Convert an already acquired, ingestion-authorised structured retrieval "
            "source into structured retrieval JSONL (never flattened to pretraining prose)."
        )
    )
    parser.add_argument(
        "--dataset-id",
        required=True,
        choices=["cisa-kev", "nist-nvd", "data-gov-in", "world-bank-open-data"],
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--meta", help="Optional .meta checksum file for nist-nvd")
    parser.add_argument("--pin-dataset-id", help="Pinned portal dataset ID for data-gov-in")
    parser.add_argument("--pin-resource-id", help="Pinned resource ID for data-gov-in")
    parser.add_argument("--publisher", help="Publisher name for data-gov-in")
    parser.add_argument("--revision-date", help="Revision date for data-gov-in")
    parser.add_argument("--indicator-id", help="Indicator ID for world-bank-open-data")
    parser.add_argument("--unit", help="Measurement unit")
    parser.add_argument("--retrieved-at", help="Retrieval timestamp for world-bank-open-data")
    args = parser.parse_args()

    # Fail closed before opening any local data file.
    item = require_ingestion_authorized(args.dataset_id)
    if not item.get("source_version_pin"):
        raise PermissionError("Dataset has no immutable source version pin")

    verified = verify_manifest_for_input(args.manifest, args.input, item)
    metadata = {
        "version": item["source_version_pin"],
        "license_id": item["license_id"],
        "source_url": item["source_url"],
        "terms_url": item.get("terms_url"),
    }

    if args.dataset_id == "cisa-kev":
        records = iter_cisa_kev_records(args.input, metadata)
    elif args.dataset_id == "nist-nvd":
        records = iter_nist_nvd_records(args.input, metadata, meta_path=args.meta)
    elif args.dataset_id == "data-gov-in":
        for req in ("pin_dataset_id", "pin_resource_id", "publisher", "revision_date"):
            if not getattr(args, req):
                parser.error(f"--{req.replace('_', '-')} is required for data-gov-in")
        records = iter_data_gov_in_records(
            args.input,
            metadata,
            dataset_id_pin=args.pin_dataset_id,
            resource_id_pin=args.pin_resource_id,
            publisher=args.publisher,
            revision_date=args.revision_date,
            unit=args.unit,
        )
    else:
        for req in ("indicator_id", "unit", "retrieved_at"):
            if not getattr(args, req):
                parser.error(f"--{req.replace('_', '-')} is required for world-bank-open-data")
        records = iter_world_bank_records(
            args.input,
            metadata,
            indicator_id=args.indicator_id,
            unit=args.unit,
            retrieved_at=args.retrieved_at,
        )

    count = write_retrieval_jsonl(records, args.output)
    print(
        json.dumps(
            {
                "dataset_id": args.dataset_id,
                "source_version": metadata["version"],
                "records_written": count,
                "verified_input": verified,
                "output": str(Path(args.output)),
                "structured_retrieval_only": True,
                "network_access": False,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
