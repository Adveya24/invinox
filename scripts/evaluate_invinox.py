"""CLI for generating data-quality and held-out checkpoint evaluation reports."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.harness import evaluate_perplexity_on_split
from evaluation.metrics import compute_data_quality_report
from model.transformer import InvinoxForCausalLM
from training.storage import verify_and_load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Invinox data-quality and checkpoint evaluation CLI.")
    parser.add_argument("--preparation-manifest")
    parser.add_argument("--privacy-summary")
    parser.add_argument("--dedup-manifest")
    parser.add_argument("--language-report")
    parser.add_argument("--tokenizer-eval-report")
    parser.add_argument("--tokenized-manifest")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--model-config")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report: dict = {
        "data_quality": compute_data_quality_report(
            preparation_manifest=args.preparation_manifest,
            privacy_summary=args.privacy_summary,
            dedup_manifest=args.dedup_manifest,
            language_report=args.language_report,
            tokenizer_eval_report=args.tokenizer_eval_report,
            tokenized_manifest=args.tokenized_manifest,
        )
    }

    if args.checkpoint_dir:
        if not args.tokenized_manifest or not args.model_config:
            parser.error("--tokenized-manifest and --model-config are required with --checkpoint-dir")
        model_cfg = json.loads(Path(args.model_config).read_text(encoding="utf-8"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = verify_and_load_checkpoint(args.checkpoint_dir, map_location="cpu", restore_rng=False)
        model = InvinoxForCausalLM(model_cfg).to(device)
        model.load_state_dict(payload["model"])
        report["model_evaluation"] = evaluate_perplexity_on_split(
            model,
            args.tokenized_manifest,
            split=args.split,
            model_config=model_cfg,
            batch_size=args.batch_size,
            device=device,
            max_batches=args.max_batches,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
