"""Final pretraining readiness gate CLI for Invinox.

Distinguishes:
1. Code readiness
2. Data readiness
3. Rights/approval readiness
4. Compute readiness
5. Full pretraining launch readiness (ALWAYS BLOCKED until every gate passes)

Does NOT weaken any approval gate, download datasets, provision cloud compute,
or start training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.registry import DEFAULT_REGISTRY, load_registry, validate_training_readiness
from data.tokenized_shards import verify_tokenized_manifest
from tokenizer.build import verify_tokenizer_artifact
from training.config import load_training_config


EXPECTED_GCP_PROJECT = "invinox"
EXPECTED_GCS_BUCKET = "gs://invinox-research-adveya24-2026"
EXPECTED_GCS_REGION = "ASIA-SOUTH1"
EXPECTED_SERVICE_ACCOUNT = "invinox-trainer@invinox.iam.gserviceaccount.com"


def _check_code_readiness(repo_root: Path) -> dict[str, Any]:
    required_paths = [
        "configs/invinox_3b.json",
        "configs/invinox_tiny.json",
        "configs/dataset_registry.json",
        "configs/training/invinox_3b_pilot.json",
        "configs/training/invinox_3b_baseline.json",
        "configs/training/invinox_3b_longrun.json",
        "data/registry.py",
        "data/acquisition_manifest.py",
        "data/source_adapters.py",
        "data/raw_readers.py",
        "data/retrieval_readers.py",
        "data/wikipedia_renderer.py",
        "data/preparation.py",
        "data/privacy/pipeline.py",
        "data/deduplication.py",
        "data/language_id.py",
        "data/language_balancing.py",
        "data/tokenized_shards.py",
        "tokenizer/build.py",
        "tokenizer/evaluate.py",
        "model/transformer.py",
        "training/config.py",
        "training/dataloader.py",
        "training/storage.py",
        "training/trainer.py",
        "evaluation/metrics.py",
        "evaluation/harness.py",
        "scripts/train_invinox.py",
    ]
    missing = [rel for rel in required_paths if not (repo_root / rel).is_file()]
    model_cfg = json.loads((repo_root / "configs" / "invinox_3b.json").read_text(encoding="utf-8"))
    return {
        "status": "READY" if not missing else "BLOCKED",
        "missing_files": missing,
        "model_config": {
            "model_name": model_cfg.get("model_name"),
            "vocab_size": model_cfg.get("vocab_size"),
            "max_sequence_length": model_cfg.get("max_sequence_length"),
            "num_layers": model_cfg.get("num_layers"),
        },
    }


def _check_rights_and_approvals(registry_path: Path) -> dict[str, Any]:
    registry = load_registry(registry_path)
    approved_ids: list[str] = []
    unapproved_details: dict[str, str] = {}

    for item in registry["datasets"]:
        ds_id = item["id"]
        try:
            validate_training_readiness(item)
            approved_ids.append(ds_id)
        except PermissionError as exc:
            unapproved_details[ds_id] = str(exc)

    return {
        "status": "READY" if approved_ids else "BLOCKED",
        "total_registered_datasets": len(registry["datasets"]),
        "approved_dataset_ids": approved_ids,
        "unapproved_count": len(unapproved_details),
        "unapproved_reasons": unapproved_details,
    }


def _check_data_readiness(
    repo_root: Path,
    *,
    tokenizer_dir: Path,
    tokenized_manifest: Path,
    privacy_audit: Path | None,
    dedup_manifest: Path | None,
    language_report: Path | None,
    model_cfg: dict[str, Any],
) -> dict[str, Any]:
    blockers: list[str] = []
    tok_info: dict[str, Any] = {"available": False, "sha256": None}
    try:
        _, tok_meta = verify_tokenizer_artifact(
            tokenizer_dir,
            expected_vocab_size=int(model_cfg["vocab_size"]),
        )
        tok_info = {
            "available": True,
            "sha256": tok_meta["tokenizer_sha256"],
            "vocab_size": tok_meta["actual_vocab_size"],
            "version": tok_meta["version"],
        }
    except Exception as exc:
        blockers.append(f"Tokenizer artifact missing or invalid ({tokenizer_dir}): {exc}")

    shards_info: dict[str, Any] = {"available": False}
    try:
        manifest = verify_tokenized_manifest(
            tokenized_manifest,
            expected_tokenizer_sha256=tok_info.get("sha256"),
            expected_sequence_length=int(model_cfg["max_sequence_length"]),
            expected_vocab_size=int(model_cfg["vocab_size"]),
        )
        shards_info = {
            "available": True,
            "total_tokens": manifest.get("total_tokens"),
            "total_documents": manifest.get("total_documents"),
            "splits": manifest.get("splits"),
            "language_distribution": manifest.get("language_distribution"),
            "source_dataset_ids": manifest.get("source_dataset_ids"),
        }
    except Exception as exc:
        blockers.append(f"Tokenized shard manifest missing or invalid ({tokenized_manifest}): {exc}")

    for label, path in (
        ("privacy_audit", privacy_audit),
        ("dedup_manifest", dedup_manifest),
        ("language_report", language_report),
    ):
        if path is None or not path.is_file():
            blockers.append(f"Missing {label} artifact")

    return {
        "status": "READY" if not blockers else "BLOCKED",
        "tokenizer": tok_info,
        "tokenized_shards": shards_info,
        "blockers": blockers,
    }


def _check_compute_readiness(
    repo_root: Path,
    training_config_path: Path,
    *,
    probe_gcloud: bool = False,
) -> dict[str, Any]:
    blockers: list[str] = []
    cfg, _ = load_training_config(training_config_path, repo_root=repo_root, require_enabled=False)
    if not cfg.enabled or cfg.approval_status != "approved":
        blockers.append(
            f"Training config '{cfg.config_name}' is disabled "
            f"(enabled={cfg.enabled}, approval_status={cfg.approval_status!r})"
        )

    if cfg.cloud_bucket != EXPECTED_GCS_BUCKET or cfg.cloud_region != EXPECTED_GCS_REGION:
        blockers.append("Cloud target bucket/region does not match expected Invinox GCS configuration")

    gcloud_status = "not_probed"
    if probe_gcloud and shutil.which("gcloud"):
        try:
            proc = subprocess.run(
                ["gcloud", "auth", "list", "--format=json"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            gcloud_status = "authenticated" if proc.returncode == 0 and proc.stdout.strip() not in ("", "[]") else "unauthenticated"
        except Exception:
            gcloud_status = "probe_failed"
    elif shutil.which("gcloud") is None:
        gcloud_status = "gcloud_not_installed"

    blockers.append(
        "Cloud GPU SKU eligibility, billing quota, and multi-GPU runtime verification must be confirmed by owner before launch"
    )

    return {
        "status": "BLOCKED" if blockers else "READY",
        "training_config": {
            "path": str(training_config_path),
            "config_name": cfg.config_name,
            "enabled": cfg.enabled,
            "approval_status": cfg.approval_status,
            "distributed_mode": cfg.distributed_mode,
            "mixed_precision": cfg.mixed_precision,
            "global_batch_tokens": cfg.global_batch_tokens(),
        },
        "cloud_target": {
            "project": EXPECTED_GCP_PROJECT,
            "bucket": EXPECTED_GCS_BUCKET,
            "region": EXPECTED_GCS_REGION,
            "service_account": EXPECTED_SERVICE_ACCOUNT,
            "gcloud_status": gcloud_status,
        },
        "blockers": blockers,
    }


def evaluate_training_readiness(
    *,
    repo_root: str | Path = ROOT,
    registry_path: str | Path = DEFAULT_REGISTRY,
    training_config_path: str | Path | None = None,
    tokenizer_dir: str | Path | None = None,
    tokenized_manifest: str | Path | None = None,
    privacy_audit: str | Path | None = None,
    dedup_manifest: str | Path | None = None,
    language_report: str | Path | None = None,
    probe_gcloud: bool = False,
) -> dict[str, Any]:
    """Produce the full multi-dimensional Invinox pretraining readiness report."""
    root = Path(repo_root)
    t_cfg_path = Path(training_config_path) if training_config_path else (root / "configs" / "training" / "invinox_3b_pilot.json")
    tok_dir = Path(tokenizer_dir) if tokenizer_dir else (root / "artifacts" / "tokenizer")
    shards_m = Path(tokenized_manifest) if tokenized_manifest else (root / "artifacts" / "shards" / "tokenized_manifest.json")

    code = _check_code_readiness(root)
    model_cfg = json.loads((root / "configs" / "invinox_3b.json").read_text(encoding="utf-8"))
    rights = _check_rights_and_approvals(Path(registry_path))
    data = _check_data_readiness(
        root,
        tokenizer_dir=tok_dir,
        tokenized_manifest=shards_m,
        privacy_audit=Path(privacy_audit) if privacy_audit else None,
        dedup_manifest=Path(dedup_manifest) if dedup_manifest else None,
        language_report=Path(language_report) if language_report else None,
        model_cfg=model_cfg,
    )
    compute = _check_compute_readiness(root, t_cfg_path, probe_gcloud=probe_gcloud)

    all_ready = (
        code["status"] == "READY"
        and rights["status"] == "READY"
        and data["status"] == "READY"
        and compute["status"] == "READY"
    )
    launch_status = "READY_FOR_EXPLICIT_OWNER_LAUNCH" if all_ready else "BLOCKED"

    return {
        "project": "Invinox",
        "code_readiness": code,
        "rights_approval_readiness": rights,
        "data_readiness": data,
        "compute_readiness": compute,
        "full_pretraining_launch_readiness": {
            "status": launch_status,
            "note": (
                "Code readiness alone does NOT authorize real dataset ingestion or 3.087B pretraining."
                if launch_status == "BLOCKED"
                else "All gates satisfied."
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Inspect Invinox 3.087B pretraining readiness.")
    parser.add_argument("--training-config", default=str(ROOT / "configs" / "training" / "invinox_3b_pilot.json"))
    parser.add_argument("--tokenizer-dir", default=str(ROOT / "artifacts" / "tokenizer"))
    parser.add_argument("--tokenized-manifest", default=str(ROOT / "artifacts" / "shards" / "tokenized_manifest.json"))
    parser.add_argument("--privacy-audit")
    parser.add_argument("--dedup-manifest")
    parser.add_argument("--language-report")
    parser.add_argument("--probe-gcloud", action="store_true")
    parser.add_argument("--json-only", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()

    report = evaluate_training_readiness(
        training_config_path=args.training_config,
        tokenizer_dir=args.tokenizer_dir,
        tokenized_manifest=args.tokenized_manifest,
        privacy_audit=args.privacy_audit,
        dedup_manifest=args.dedup_manifest,
        language_report=args.language_report,
        probe_gcloud=args.probe_gcloud,
    )
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.json_only:
        print("=== INVINOX PRETRAINING READINESS REPORT ===")
        print(f"Code readiness:            {report['code_readiness']['status']}")
        print(f"Rights/approval readiness: {report['rights_approval_readiness']['status']} "
              f"({len(report['rights_approval_readiness']['approved_dataset_ids'])}/"
              f"{report['rights_approval_readiness']['total_registered_datasets']} approved)")
        print(f"Data readiness:            {report['data_readiness']['status']}")
        print(f"Compute readiness:         {report['compute_readiness']['status']}")
        print(f"FULL PRETRAINING LAUNCH:   {report['full_pretraining_launch_readiness']['status']}")
        print()

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
