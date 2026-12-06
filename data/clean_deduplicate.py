import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata

from datetime import datetime, timezone
from pathlib import Path


def clean_text(text):
    """Normalize text without aggressively rewriting its content."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "")

    text = "".join(
        char if unicodedata.category(char) != "Cc"
        or char in "\n\t\r" else " "
        for char in text
    )

    text = re.sub(r"\s+", " ", text).strip()
    return text


def quality_check(text, min_chars=100, max_chars=1_000_000):
    if len(text) < min_chars or len(text) > max_chars:
        return False

    alphanumeric = sum(char.isalnum() for char in text)
    if alphanumeric / max(len(text), 1) < 0.25:
        return False

    if re.search(r"(.)\1{80,}", text):
        return False

    return True


def process_jsonl(
    input_path,
    output_path,
    database_path,
    dataset_id,
    dataset_card_url,
    license_id,
    terms_url="",
    min_chars=100,
):
    stats = {
        "input_documents": 0,
        "kept": 0,
        "duplicates": 0,
        "rejected": 0,
        "malformed": 0,
    }

    input_path = Path(input_path)
    output_path = Path(output_path)
    database_path = Path(database_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    db = sqlite3.connect(database_path)

    try:
        db.execute("""
            CREATE TABLE IF NOT EXISTS seen_documents (
                sha256 TEXT PRIMARY KEY
            )
        """)

        with input_path.open("r", encoding="utf-8") as source, \
             output_path.open("w", encoding="utf-8") as destination:

            for line in source:
                stats["input_documents"] += 1

                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    stats["malformed"] += 1
                    continue

                if not isinstance(record, dict):
                    stats["rejected"] += 1
                    continue

                raw_text = record.get("text")

                if not isinstance(raw_text, str):
                    stats["rejected"] += 1
                    continue

                text = clean_text(raw_text)

                if not quality_check(text, min_chars=min_chars):
                    stats["rejected"] += 1
                    continue

                digest = hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest()

                cursor = db.execute(
                    "INSERT OR IGNORE INTO seen_documents VALUES (?)",
                    (digest,),
                )

                if cursor.rowcount == 0:
                    stats["duplicates"] += 1
                    continue

                output_record = {
                    "text": text,
                    "content_sha256": digest,
                    "source": {
                        "dataset_id": dataset_id,
                        "dataset_card_url": dataset_card_url,
                        "license_id": license_id,
                        "terms_url": terms_url,
                        "document_id": record.get("id"),
                        "document_url": record.get("url"),
                        "language": record.get("language"),
                    },
                }

                destination.write(
                    json.dumps(output_record, ensure_ascii=False) + "\n"
                )

                stats["kept"] += 1

                if stats["kept"] % 1000 == 0:
                    db.commit()

        db.commit()

    finally:
        db.close()

    stats["processed_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    summary_path = output_path.with_suffix(".summary.json")

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Invinox streaming JSONL cleaning and exact deduplication"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dedupe-db", required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--dataset-card-url", required=True)
    parser.add_argument("--license-id", required=True)
    parser.add_argument("--terms-url", default="")
    parser.add_argument("--min-chars", type=int, default=100)

    args = parser.parse_args()

    stats = process_jsonl(
        input_path=args.input,
        output_path=args.output,
        database_path=args.dedupe_db,
        dataset_id=args.dataset_id,
        dataset_card_url=args.dataset_card_url,
        license_id=args.license_id,
        terms_url=args.terms_url,
        min_chars=args.min_chars,
    )

    print("\n========== IN VINOX DATA PIPELINE ==========")

    for key, value in stats.items():
        print(f"{key:22}: {value}")

    print("\nCleaning pipeline completed.")


if __name__ == "__main__":
    main()
