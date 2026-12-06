"""Registry-gated CLI for running the offline privacy, redaction, and URL safety pipeline."""
import argparse
import json

from data.privacy.pipeline import PrivacyConfig, screen_jsonl_stream
from data.registry import require_ingestion_authorized


def main():
    parser = argparse.ArgumentParser(
        description="Run offline privacy screening, redaction, and URL defanging on canonical JSONL."
    )
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--quarantine", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--quarantine-threshold", type=int, default=5)
    parser.add_argument("--high-severity-threshold", type=int, default=2)
    parser.add_argument("--defang-all-urls", action="store_true")
    args = parser.parse_args()

    # Fail closed before opening any dataset file.
    require_ingestion_authorized(args.dataset_id)

    cfg = PrivacyConfig(
        quarantine_finding_threshold=args.quarantine_threshold,
        quarantine_high_severity_threshold=args.high_severity_threshold,
        defang_all_urls=args.defang_all_urls,
    )
    summary = screen_jsonl_stream(
        args.input,
        args.output,
        args.quarantine,
        args.audit,
        config=cfg,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
