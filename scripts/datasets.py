import argparse
import json
import re

from datetime import datetime, timezone
from pathlib import Path

from data.registry import load_registry, require_approved_dataset

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/dataset_registry.json"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save_registry(registry):
    temporary = REGISTRY.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(registry, file, indent=2, ensure_ascii=False)

    temporary.replace(REGISTRY)


def get_entry(registry, dataset_id):
    matches = [
        item for item in registry["datasets"]
        if item["id"] == dataset_id
    ]

    if len(matches) != 1:
        raise ValueError(f"Unknown or duplicated dataset: {dataset_id}")

    return matches[0]


def add_candidate(args):
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", args.id):
        raise ValueError("Use a lowercase ID with letters, digits, dots, or hyphens")

    registry = load_registry()

    if any(x["id"] == args.id for x in registry["datasets"]):
        raise ValueError("Dataset ID already exists")

    record = {
        "id": args.id,
        "name": args.name,
        "provider": args.provider,
        "source_url": args.source_url,
        "dataset_card_url": args.dataset_card_url,
        "license_id": args.license_id,
        "license_url": args.license_url,
        "terms_url": args.terms_url,
        "categories": [x.strip() for x in args.categories.split(",") if x.strip()],
        "languages": [x.strip() for x in args.languages.split(",") if x.strip()],
        "estimated_tokens": args.estimated_tokens,
        "notes": args.notes,
        "status": "candidate",
        "license_review_status": "pending",
        "license_review_note": None,
        "created_at": timestamp(),
        "approved_at": None,
        "rejected_at": None
    }

    registry["datasets"].append(record)
    save_registry(registry)

    print(f"Candidate added: {args.id}")
    print("No files downloaded. No training permission granted.")


def list_datasets(args):
    registry = load_registry()

    if not registry["datasets"]:
        print("No datasets registered yet.")
        return

    for item in registry["datasets"]:
        print(
            f"\n{item['id']} | {item['name']}\n"
            f"  Status: {item['status']}\n"
            f"  Categories: {', '.join(item['categories'])}\n"
            f"  Licence: {item['license_id']}\n"
            f"  Licence review: {item['license_review_status']}"
        )


def review_license(args):
    registry = load_registry()
    item = get_entry(registry, args.id)

    if item["status"] != "candidate":
        raise ValueError("Only candidates can receive a licence review")

    item["license_review_status"] = args.decision
    item["license_review_note"] = args.note
    item["license_review_recorded_at"] = timestamp()

    save_registry(registry)

    print(f"Licence review recorded: {args.decision}")


def approve(args):
    registry = load_registry()
    item = get_entry(registry, args.id)

    if item["status"] != "candidate":
        raise ValueError("Only candidate datasets can be approved")

    if item["license_review_status"] != "recorded":
        raise PermissionError("Record a licence review before approval")

    print(f"\nDataset: {item['name']}")
    print(f"Licence: {item['license_id']}")
    print(f"Source: {item['source_url']}")
    print(f"Categories: {', '.join(item['categories'])}")

    confirmation = input(
        f"\nType APPROVE {args.id} to permit training: "
    )

    if confirmation != f"APPROVE {args.id}":
        print("Approval cancelled.")
        return

    item["status"] = "approved"
    item["approved_at"] = timestamp()

    save_registry(registry)
    print("Dataset approved for the training pipeline.")


def reject(args):
    registry = load_registry()
    item = get_entry(registry, args.id)

    if item["status"] != "candidate":
        raise ValueError("Only candidates can be rejected")

    confirmation = input(
        f"Type REJECT {args.id} to exclude this dataset: "
    )

    if confirmation != f"REJECT {args.id}":
        print("Rejection cancelled.")
        return

    item["status"] = "rejected"
    item["rejected_at"] = timestamp()

    save_registry(registry)
    print("Dataset rejected.")


def check_approved(args):
    item = require_approved_dataset(args.id)
    print(f"APPROVED: {item['name']}")


def export_approved(args):
    registry = load_registry()

    approved = [
        item for item in registry["datasets"]
        if item["status"] == "approved"
        and item["license_review_status"] == "recorded"
        and item.get("license_review_note")
    ]

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", encoding="utf-8") as file:
        json.dump(
            {"schema_version": 1, "datasets": approved},
            file,
            indent=2
        )

    print(f"Exported {len(approved)} approved datasets.")
    print(f"Manifest: {destination}")


def main():
    parser = argparse.ArgumentParser(
        description="Invinox dataset registry and approval manager"
    )

    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list")

    add = commands.add_parser("add-candidate")
    add.add_argument("--id", required=True)
    add.add_argument("--name", required=True)
    add.add_argument("--provider", required=True)
    add.add_argument("--source-url", required=True)
    add.add_argument("--dataset-card-url", required=True)
    add.add_argument("--license-id", required=True)
    add.add_argument("--license-url", required=True)
    add.add_argument("--terms-url", default="")
    add.add_argument("--categories", required=True)
    add.add_argument("--languages", default="unknown")
    add.add_argument("--estimated-tokens", type=int)
    add.add_argument("--notes", default="")
    add.set_defaults(func=add_candidate)

    review = commands.add_parser("review-license")
    review.add_argument("--id", required=True)
    review.add_argument("--decision", choices=["recorded", "blocked"], required=True)
    review.add_argument("--note", required=True)
    review.set_defaults(func=review_license)

    approval = commands.add_parser("approve")
    approval.add_argument("--id", required=True)
    approval.set_defaults(func=approve)

    rejection = commands.add_parser("reject")
    rejection.add_argument("--id", required=True)
    rejection.set_defaults(func=reject)

    check = commands.add_parser("check-approved")
    check.add_argument("--id", required=True)
    check.set_defaults(func=check_approved)

    export = commands.add_parser("export-approved")
    export.add_argument(
        "--output",
        default="configs/approved_datasets.json"
    )
    export.set_defaults(func=export_approved)

    args = parser.parse_args()

    if args.command == "list":
        list_datasets(args)
    else:
        args.func(args)


if __name__ == "__main__":
    main()
