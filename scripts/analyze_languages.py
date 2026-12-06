"""Registry-gated CLI for language identification and balancing analysis."""
import argparse
import json
from pathlib import Path

from data.language_balancing import BalancingConfig, compute_language_balancing_report
from data.registry import require_ingestion_authorized


def main():
    parser = argparse.ArgumentParser(
        description="Analyze language distribution and compute balancing weights on authorized JSONL."
    )
    parser.add_argument("--dataset-id", nargs="+", required=True)
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--max-upsample-factor", type=float, default=5.0)
    args = parser.parse_args()

    for ds_id in args.dataset_id:
        require_ingestion_authorized(ds_id)

    cfg = BalancingConfig(alpha=args.alpha, max_upsample_factor=args.max_upsample_factor)
    report = compute_language_balancing_report(args.input, config=cfg)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
