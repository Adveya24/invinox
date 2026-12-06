import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from data.registry import (
    load_registry,
    require_approved_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs" / "dataset_registry.json"
SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")
MOVING_REFS = {"main", "master", "latest", "head", "develop"}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save_registry(registry):
    temporary = REGISTRY.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(registry, file, indent=2, ensure_ascii=False)
        file.write("\n")
    temporary.replace(REGISTRY)


def get_entry(registry, dataset_id):
    matches = [x for x in registry["datasets"] if x.get("id") == dataset_id]
    if len(matches) != 1:
        raise ValueError(f"Unknown or duplicated dataset: {dataset_id}")
    return matches[0]


def require_candidate(item):
    if item.get("status") != "candidate":
        raise ValueError("Only candidate datasets can advance through this workflow")


def require_confirmation(actual, expected):
    if actual != expected:
        raise PermissionError(f"Confirmation mismatch. Type exactly: {expected}")


def require_sha256(value, label):
    if not SHA256_RE.fullmatch(value or ""):
        raise ValueError(f"{label} must be a 64-character hexadecimal SHA-256")


def list_datasets(_args):
    registry = load_registry()
    if not registry["datasets"]:
        print("No datasets registered.")
        return
    for item in registry["datasets"]:
        print(
            f"\n{item['id']} | {item['name']}\n"
            f"  Rights: {item.get('license_review_status', 'pending')}\n"
            f"  Acquisition: {item.get('acquisition_status', 'not_authorized')}\n"
            f"  Download: {item.get('download_status', 'not_downloaded')}\n"
            f"  Ingestion: {item.get('ingestion_status', 'not_approved')}\n"
            f"  Training: {item.get('training_status', 'not_approved')}"
        )


def show_dataset(args):
    registry = load_registry()
    item = get_entry(registry, args.id)
    print(json.dumps(item, indent=2, ensure_ascii=False))


def rights_review(args):
    registry = load_registry()
    item = get_entry(registry, args.id)
    require_candidate(item)
    if not args.evidence_url.strip():
        raise ValueError("An evidence URL is required for a rights-review record")
    item["license_review_status"] = args.decision
    item["license_review_note"] = args.note
    item["license_evidence_url"] = args.evidence_url
    item["license_review_recorded_at"] = timestamp()
    # Rights clearance is a recorded project decision, not legal advice.
    if args.decision != "cleared":
        item["acquisition_status"] = "not_authorized"
        item["download_status"] = "not_downloaded"
        item["ingestion_status"] = "not_approved"
        item["training_status"] = "not_approved"
    save_registry(registry)
    print(f"Rights-review decision recorded: {args.decision}")
    print("This records the review; it is not a legal opinion or acquisition permission.")


def pin_source(args):
    registry = load_registry()
    item = get_entry(registry, args.id)
    require_candidate(item)
    version = args.version.strip()
    if version.lower() in MOVING_REFS or version.endswith("/main") or version.endswith("/master"):
        raise ValueError("Use an immutable release, commit, DOI version, dated snapshot or dataset revision")
    if len(version) < 4:
        raise ValueError("Source version pin is too short; provide an exact immutable identifier")
    item["source_version_pin"] = version
    item["source_file_selection"] = args.files
    item["source_pin_recorded_at"] = timestamp()
    save_registry(registry)
    print(f"Source pin recorded for {args.id}. No download performed.")


def authorize_acquisition(args):
    registry = load_registry()
    item = get_entry(registry, args.id)
    require_candidate(item)
    if item.get("license_review_status") != "cleared":
        raise PermissionError("Rights review must be cleared before acquisition can be authorised")
    if not item.get("source_version_pin") or not item.get("source_file_selection"):
        raise PermissionError("Pin an exact source version and file selection first")
    require_confirmation(args.confirm, f"AUTHORIZE ACQUISITION {args.id}")
    item["acquisition_status"] = "authorized"
    item["acquisition_authorized_at"] = timestamp()
    save_registry(registry)
    print(f"Acquisition authorised for {args.id}. This command does not download anything.")


def mark_acquired(args):
    registry = load_registry()
    item = get_entry(registry, args.id)
    require_candidate(item)
    if item.get("acquisition_status") != "authorized":
        raise PermissionError("Acquisition must be explicitly authorised first")
    require_sha256(args.manifest_sha256, "File manifest SHA-256")
    if not args.manifest_uri.strip():
        raise ValueError("Manifest URI is required")
    item["files_manifest_uri"] = args.manifest_uri
    item["files_manifest_sha256"] = args.manifest_sha256.lower()
    item["download_status"] = "acquired"
    item["acquisition_status"] = "acquired"
    item["acquired_at"] = timestamp()
    save_registry(registry)
    print(f"Acquisition metadata recorded for {args.id}. No files were downloaded by this command.")


def authorize_ingestion(args):
    registry = load_registry()
    item = get_entry(registry, args.id)
    require_candidate(item)
    if item.get("acquisition_status") != "acquired" or item.get("download_status") != "acquired":
        raise PermissionError("Verified acquisition must be recorded before ingestion approval")
    if not item.get("files_manifest_sha256"):
        raise PermissionError("Acquisition manifest SHA-256 is missing")
    require_confirmation(args.confirm, f"AUTHORIZE INGESTION {args.id}")
    item["ingestion_status"] = "authorized"
    item["ingestion_authorized_at"] = timestamp()
    save_registry(registry)
    print(f"Ingestion authorised for {args.id}. This command does not process files.")


def mark_ingested(args):
    registry = load_registry()
    item = get_entry(registry, args.id)
    require_candidate(item)
    if item.get("ingestion_status") != "authorized":
        raise PermissionError("Ingestion must be explicitly authorised first")
    require_sha256(args.processed_manifest_sha256, "Processed manifest SHA-256")
    if not args.audit_note.strip():
        raise ValueError("A processing and quality-audit note is required")
    item["ingestion_manifest_sha256"] = args.processed_manifest_sha256.lower()
    item["processing_audit_note"] = args.audit_note
    item["ingestion_status"] = "ingested"
    item["ingested_at"] = timestamp()
    save_registry(registry)
    print(f"Processed-data metadata recorded for {args.id}.")


def authorize_training(args):
    registry = load_registry()
    item = get_entry(registry, args.id)
    require_candidate(item)
    if item.get("license_review_status") != "cleared":
        raise PermissionError("Rights review is not cleared")
    if item.get("acquisition_status") != "acquired":
        raise PermissionError("Acquisition is not recorded")
    if item.get("ingestion_status") != "ingested":
        raise PermissionError("Ingestion and quality audit are not recorded")
    if not item.get("ingestion_manifest_sha256") or not item.get("processing_audit_note"):
        raise PermissionError("Processed-data integrity or audit evidence is missing")
    if not args.note.strip():
        raise ValueError("A training-use decision note is required")
    require_confirmation(args.confirm, f"AUTHORIZE TRAINING {args.id}")
    item["training_status"] = "approved"
    item["training_approval_note"] = args.note
    item["training_approved_at"] = timestamp()
    save_registry(registry)
    print(f"Training permission recorded for {args.id}.")


def check_approved(args):
    item = require_approved_dataset(args.id)
    print(f"TRAINING READY: {item['name']}")


def export_approved(args):
    registry = load_registry()
    approved = []
    for item in registry["datasets"]:
        if item.get("training_status") == "approved":
            approved.append(require_approved_dataset(item["id"]))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as file:
        json.dump({"schema_version": 1, "datasets": approved}, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(f"Exported {len(approved)} fully approved datasets to {destination}")


def main():
    parser = argparse.ArgumentParser(description="Invinox staged dataset rights and approval manager")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list").set_defaults(func=list_datasets)

    show = commands.add_parser("show")
    show.add_argument("--id", required=True)
    show.set_defaults(func=show_dataset)

    rights = commands.add_parser("rights-review")
    rights.add_argument("--id", required=True)
    rights.add_argument("--decision", choices=["pending", "cleared", "blocked"], required=True)
    rights.add_argument("--note", required=True)
    rights.add_argument("--evidence-url", required=True)
    rights.set_defaults(func=rights_review)

    pin = commands.add_parser("pin-source")
    pin.add_argument("--id", required=True)
    pin.add_argument("--version", required=True)
    pin.add_argument("--files", required=True, help="Exact file names, subset or API query selection")
    pin.set_defaults(func=pin_source)

    acquisition = commands.add_parser("authorize-acquisition")
    acquisition.add_argument("--id", required=True)
    acquisition.add_argument("--confirm", required=True)
    acquisition.set_defaults(func=authorize_acquisition)

    acquired = commands.add_parser("mark-acquired")
    acquired.add_argument("--id", required=True)
    acquired.add_argument("--manifest-uri", required=True)
    acquired.add_argument("--manifest-sha256", required=True)
    acquired.set_defaults(func=mark_acquired)

    ingestion = commands.add_parser("authorize-ingestion")
    ingestion.add_argument("--id", required=True)
    ingestion.add_argument("--confirm", required=True)
    ingestion.set_defaults(func=authorize_ingestion)

    ingested = commands.add_parser("mark-ingested")
    ingested.add_argument("--id", required=True)
    ingested.add_argument("--processed-manifest-sha256", required=True)
    ingested.add_argument("--audit-note", required=True)
    ingested.set_defaults(func=mark_ingested)

    training = commands.add_parser("authorize-training")
    training.add_argument("--id", required=True)
    training.add_argument("--note", required=True)
    training.add_argument("--confirm", required=True)
    training.set_defaults(func=authorize_training)

    check = commands.add_parser("check-approved")
    check.add_argument("--id", required=True)
    check.set_defaults(func=check_approved)

    export = commands.add_parser("export-approved")
    export.add_argument("--output", default="configs/approved_datasets.json")
    export.set_defaults(func=export_approved)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
