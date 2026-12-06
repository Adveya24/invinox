"""Final pretraining readiness gate CLI for Invinox.

Distinguishes five independent dimensions:
1. ``code_readiness``
2. ``rights_approval_readiness`` (checks every dataset actually used by the tokenized manifest)
3. ``data_readiness`` (verifies tokenizer, shards, privacy, dedup, and language reports via schemas & hashes)
4. ``compute_readiness`` (requires enabled training config + explicit read-only compute attestation)
5. ``full_pretraining_launch_readiness`` (BLOCKED unless all 4 dimensions + owner launch confirmation pass)

Read-only: never modifies registry approvals, downloads datasets, creates cloud
resources, or spends funds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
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
EXPECTED_IAM_ROLE = "roles/storage.objectUser"
SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _check_rights_and_approvals(
    registry_path: Path,
    *,
    used_dataset_ids: list[str] | None,
) -> dict[str, Any]:
    registry = load_registry(registry_path)
    by_id = {item["id"]: item for item in registry["datasets"]}

    all_approved: list[str] = []
    for item in registry["datasets"]:
        try:
            validate_training_readiness(item)
            all_approved.append(item["id"])
        except PermissionError:
            pass

    if not used_dataset_ids:
        unapproved_details: dict[str, str] = {}
        for item in registry["datasets"]:
            if item["id"] not in all_approved:
                try:
                    validate_training_readiness(item)
                except PermissionError as exc:
                    unapproved_details[item["id"]] = str(exc)
        return {
            "status": "BLOCKED",
            "total_registered_datasets": len(registry["datasets"]),
            "used_dataset_ids": [],
            "approved_used_dataset_ids": [],
            "approved_registry_dataset_ids": all_approved,
            "unapproved_used_reasons": {
                "_manifest": "No verified tokenized manifest source_dataset_ids found to authorize"
            },
            "registry_unapproved_count": len(unapproved_details),
        }

    approved_used: list[str] = []
    unapproved_used: dict[str, str] = {}
    for ds_id in used_dataset_ids:
        if ds_id not in by_id:
            unapproved_used[ds_id] = f"Dataset '{ds_id}' is not registered in {registry_path}"
            continue
        try:
            validate_training_readiness(by_id[ds_id])
            approved_used.append(ds_id)
        except PermissionError as exc:
            unapproved_used[ds_id] = str(exc)

    return {
        "status": "READY" if (approved_used and not unapproved_used) else "BLOCKED",
        "total_registered_datasets": len(registry["datasets"]),
        "used_dataset_ids": list(used_dataset_ids),
        "approved_used_dataset_ids": approved_used,
        "approved_registry_dataset_ids": all_approved,
        "unapproved_used_reasons": unapproved_used,
        "registry_unapproved_count": len(registry["datasets"]) - len(all_approved),
    }


def _verify_privacy_report(
    privacy_path: Path | None,
    source_manifest_hashes: dict[str, str],
) -> tuple[dict[str, Any], list[str]]:
    if privacy_path is None or not privacy_path.is_file():
        return {"available": False}, ["Missing privacy_summary/privacy_audit artifact"]
    try:
        data = json.loads(privacy_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"available": False}, [f"Invalid privacy report JSON: {exc}"]

    required = ("input_records", "kept", "redacted", "quarantined", "malformed", "total_findings", "category_counts", "output", "quarantine", "audit")
    missing = [k for k in required if k not in data]
    if missing:
        return {"available": False}, ["Privacy report missing required schema fields: " + ", ".join(missing)]
    if int(data["kept"]) + int(data["redacted"]) + int(data["quarantined"]) + int(data["malformed"]) != int(data["input_records"]):
        return {"available": False}, ["Privacy report record accounting does not sum to input_records"]

    actual_sha = _sha256_file(privacy_path)
    expected_sha = source_manifest_hashes.get("privacy_summary_sha256")
    if expected_sha and actual_sha.lower() != str(expected_sha).lower():
        return {"available": False}, ["Privacy report SHA-256 does not match tokenized manifest source_manifest_hashes"]

    return {
        "available": True,
        "sha256": actual_sha,
        "input_records": data["input_records"],
        "quarantined": data["quarantined"],
        "total_findings": data["total_findings"],
    }, []


def _verify_dedup_report(
    dedup_path: Path | None,
    shards_manifest: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[str]]:
    if dedup_path is None or not dedup_path.is_file():
        return {"available": False}, ["Missing dedup_manifest artifact"]
    try:
        data = json.loads(dedup_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"available": False}, [f"Invalid dedup_manifest JSON: {exc}"]

    required = ("input_records", "exact_unique_records", "exact_duplicates", "near_duplicates_removed", "kept_unique", "split_counts", "output_sha256", "config")
    missing = [k for k in required if k not in data]
    if missing:
        return {"available": False}, ["dedup_manifest missing required schema fields: " + ", ".join(missing)]

    blockers: list[str] = []
    actual_sha = _sha256_file(dedup_path)
    source_hashes = (shards_manifest or {}).get("source_manifest_hashes") or {}
    expected_sha = source_hashes.get("dedup_manifest_sha256")
    if expected_sha and actual_sha.lower() != str(expected_sha).lower():
        blockers.append("dedup_manifest SHA-256 does not match tokenized manifest source_manifest_hashes")

    out_hashes = data.get("output_sha256") or {}
    if shards_manifest is not None:
        splits = shards_manifest.get("splits") or {}
        for split_name in splits:
            expected_input_sha = source_hashes.get(f"input:{split_name}")
            dedup_split_sha = out_hashes.get(f"{split_name}.jsonl")
            if expected_input_sha and dedup_split_sha and expected_input_sha != dedup_split_sha:
                blockers.append(f"dedup_manifest output_sha256 for '{split_name}.jsonl' does not match tokenized manifest input:{split_name}")
            dedup_docs = (data.get("split_counts") or {}).get(split_name)
            shard_docs = splits[split_name].get("documents")
            if dedup_docs is not None and shard_docs is not None and int(dedup_docs) != int(shard_docs):
                blockers.append(f"dedup_manifest document count ({dedup_docs}) != tokenized manifest ({shard_docs}) for split '{split_name}'")

    return {
        "available": len(blockers) == 0,
        "sha256": actual_sha,
        "kept_unique": data["kept_unique"],
        "exact_duplicates": data["exact_duplicates"],
        "near_duplicates_removed": data["near_duplicates_removed"],
    }, blockers


def _verify_language_report(
    lang_path: Path | None,
    shards_manifest: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[str]]:
    if lang_path is None or not lang_path.is_file():
        return {"available": False}, ["Missing language_report artifact"]
    try:
        data = json.loads(lang_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"available": False}, [f"Invalid language_report JSON: {exc}"]

    required = (
        "total_documents",
        "natural_documents_per_language",
        "natural_tokens_per_language",
        "sources_per_language",
        "unknown_language_fraction",
        "sampling_multipliers",
        "effective_expected_training_distribution",
        "split_distributions_unresampled",
        "sampling_schedule",
    )
    missing = [k for k in required if k not in data]
    if missing:
        return {"available": False}, ["language_report missing required schema fields: " + ", ".join(missing)]

    blockers: list[str] = []
    actual_sha = _sha256_file(lang_path)
    source_hashes = (shards_manifest or {}).get("source_manifest_hashes") or {}
    expected_sha = source_hashes.get("language_report_sha256")
    if expected_sha and actual_sha.lower() != str(expected_sha).lower():
        blockers.append("language_report SHA-256 does not match tokenized manifest source_manifest_hashes")

    if shards_manifest is not None:
        if int(data["total_documents"]) != int(shards_manifest.get("total_documents", -1)):
            blockers.append(
                f"language_report total_documents ({data['total_documents']}) != tokenized manifest ({shards_manifest.get('total_documents')})"
            )
        report_sources = {
            src
            for srcs in (data.get("sources_per_language") or {}).values()
            for src in srcs
        }
        shard_sources = set(shards_manifest.get("source_dataset_ids") or [])
        if report_sources and shard_sources and not report_sources.issubset(shard_sources):
            blockers.append("language_report sources_per_language includes sources absent from tokenized manifest")

    return {
        "available": len(blockers) == 0,
        "sha256": actual_sha,
        "total_documents": data["total_documents"],
        "unknown_language_fraction": data["unknown_language_fraction"],
        "languages": sorted((data.get("natural_documents_per_language") or {}).keys()),
    }, blockers


def _check_data_readiness(
    *,
    tokenizer_dir: Path,
    tokenized_manifest: Path,
    privacy_audit: Path | None,
    dedup_manifest: Path | None,
    language_report: Path | None,
    model_cfg: dict[str, Any],
    expected_tokenizer_sha256: str | None,
) -> tuple[dict[str, Any], list[str]]:
    blockers: list[str] = []
    tok_info: dict[str, Any] = {"available": False, "sha256": None}
    try:
        _, tok_meta = verify_tokenizer_artifact(
            tokenizer_dir,
            expected_sha256=expected_tokenizer_sha256,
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

    shards_manifest: dict[str, Any] | None = None
    shards_info: dict[str, Any] = {"available": False}
    try:
        shards_manifest = verify_tokenized_manifest(
            tokenized_manifest,
            expected_tokenizer_sha256=tok_info.get("sha256"),
            expected_sequence_length=int(model_cfg["max_sequence_length"]),
            expected_vocab_size=int(model_cfg["vocab_size"]),
        )
        shards_info = {
            "available": True,
            "total_tokens": shards_manifest.get("total_tokens"),
            "total_documents": shards_manifest.get("total_documents"),
            "splits": shards_manifest.get("splits"),
            "language_distribution": shards_manifest.get("language_distribution"),
            "source_dataset_ids": shards_manifest.get("source_dataset_ids"),
            "processing_config_hash": shards_manifest.get("processing_config_hash"),
        }
    except Exception as exc:
        blockers.append(f"Tokenized shard manifest missing or invalid ({tokenized_manifest}): {exc}")

    source_hashes = (shards_manifest or {}).get("source_manifest_hashes") or {}
    priv_info, priv_errs = _verify_privacy_report(privacy_audit, source_hashes)
    dedup_info, dedup_errs = _verify_dedup_report(dedup_manifest, shards_manifest)
    lang_info, lang_errs = _verify_language_report(language_report, shards_manifest)
    blockers.extend(priv_errs + dedup_errs + lang_errs)

    used_ids = list((shards_manifest or {}).get("source_dataset_ids") or [])
    result = {
        "status": "READY" if not blockers else "BLOCKED",
        "tokenizer": tok_info,
        "tokenized_shards": shards_info,
        "privacy_report": priv_info,
        "dedup_report": dedup_info,
        "language_report": lang_info,
        "blockers": blockers,
    }
    return result, used_ids


def _verify_compute_attestation(
    attestation_path: Path | None,
    cfg: Any,
) -> tuple[dict[str, Any], list[str]]:
    if attestation_path is None or not attestation_path.is_file():
        return {"verified": False}, [
            "Missing compute attestation file (--compute-attestation) verifying GCP billing, GPU quota, and IAM"
        ]
    try:
        att = json.loads(attestation_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"verified": False}, [f"Invalid compute attestation JSON: {exc}"]

    blockers: list[str] = []
    if att.get("schema_version") != 1:
        blockers.append("Compute attestation schema_version must be 1")
    if att.get("project") != EXPECTED_GCP_PROJECT:
        blockers.append(f"Compute attestation project must be {EXPECTED_GCP_PROJECT!r}")
    if att.get("bucket") != EXPECTED_GCS_BUCKET:
        blockers.append(f"Compute attestation bucket must be {EXPECTED_GCS_BUCKET!r}")
    if att.get("region") != EXPECTED_GCS_REGION:
        blockers.append(f"Compute attestation region must be {EXPECTED_GCS_REGION!r}")
    if att.get("service_account") != EXPECTED_SERVICE_ACCOUNT:
        blockers.append(f"Compute attestation service_account must be {EXPECTED_SERVICE_ACCOUNT!r}")
    if att.get("iam_role") != EXPECTED_IAM_ROLE:
        blockers.append(f"Compute attestation iam_role must be {EXPECTED_IAM_ROLE!r}")
    if att.get("billing_verified") is not True:
        blockers.append("Compute attestation billing_verified must be true")
    if att.get("gpu_quota_verified") is not True:
        blockers.append("Compute attestation gpu_quota_verified must be true")
    if int(att.get("verified_world_size", -1)) != cfg.world_size_target:
        blockers.append(
            f"Compute attestation verified_world_size ({att.get('verified_world_size')}) != config world_size_target ({cfg.world_size_target})"
        )
    if att.get("verified_mixed_precision") != cfg.mixed_precision:
        blockers.append(
            f"Compute attestation verified_mixed_precision ({att.get('verified_mixed_precision')!r}) != config ({cfg.mixed_precision!r})"
        )
    if not str(att.get("target_machine_type") or "").strip():
        blockers.append("Compute attestation target_machine_type is missing")
    if not str(att.get("verified_at") or "").strip() or not str(att.get("verified_by") or "").strip():
        blockers.append("Compute attestation verified_at and verified_by are required")

    return {
        "verified": len(blockers) == 0,
        "sha256": _sha256_file(attestation_path),
        "target_machine_type": att.get("target_machine_type"),
        "verified_world_size": att.get("verified_world_size"),
        "verified_by": att.get("verified_by"),
        "verified_at": att.get("verified_at"),
        "owner_launch_authorized": att.get("owner_launch_authorized") is True,
    }, blockers


def _check_compute_readiness(
    repo_root: Path,
    training_config_path: Path,
    *,
    compute_attestation_path: Path | None = None,
    probe_gcloud: bool = False,
) -> dict[str, Any]:
    blockers: list[str] = []
    cfg, _ = load_training_config(training_config_path, repo_root=repo_root, require_enabled=False)
    if not cfg.enabled or cfg.approval_status != "approved":
        blockers.append(
            f"Training config '{cfg.config_name}' is disabled "
            f"(enabled={cfg.enabled}, approval_status={cfg.approval_status!r})"
        )
    if not SHA256_RE.fullmatch(cfg.tokenizer_sha256 or ""):
        blockers.append("Training config tokenizer_sha256 must be pinned to a 64-char SHA-256")
    if cfg.cloud_bucket != EXPECTED_GCS_BUCKET or cfg.cloud_region != EXPECTED_GCS_REGION:
        blockers.append("Cloud target bucket/region does not match expected Invinox GCS configuration")

    attestation_info, att_blockers = _verify_compute_attestation(compute_attestation_path, cfg)
    blockers.extend(att_blockers)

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

    return {
        "status": "READY" if not blockers else "BLOCKED",
        "training_config": {
            "path": str(training_config_path),
            "config_name": cfg.config_name,
            "enabled": cfg.enabled,
            "approval_status": cfg.approval_status,
            "tokenizer_sha256": cfg.tokenizer_sha256,
            "distributed_mode": cfg.distributed_mode,
            "mixed_precision": cfg.mixed_precision,
            "world_size_target": cfg.world_size_target,
            "global_batch_tokens": cfg.global_batch_tokens(),
        },
        "cloud_target": {
            "project": EXPECTED_GCP_PROJECT,
            "bucket": EXPECTED_GCS_BUCKET,
            "region": EXPECTED_GCS_REGION,
            "service_account": EXPECTED_SERVICE_ACCOUNT,
            "gcloud_status": gcloud_status,
        },
        "compute_attestation": attestation_info,
        "blockers": blockers,
    }


def evaluate_training_readiness(
    *,
    repo_root: str | Path = ROOT,
    registry_path: str | Path = DEFAULT_REGISTRY,
    model_config_path: str | Path | None = None,
    training_config_path: str | Path | None = None,
    tokenizer_dir: str | Path | None = None,
    tokenized_manifest: str | Path | None = None,
    privacy_audit: str | Path | None = None,
    dedup_manifest: str | Path | None = None,
    language_report: str | Path | None = None,
    compute_attestation: str | Path | None = None,
    owner_launch_confirmed: bool = False,
    probe_gcloud: bool = False,
) -> dict[str, Any]:
    """Produce the full multi-dimensional Invinox pretraining readiness report."""
    root = Path(repo_root)
    t_cfg_path = Path(training_config_path) if training_config_path else (root / "configs" / "training" / "invinox_3b_pilot.json")
    t_cfg, m_cfg_from_tcfg = load_training_config(t_cfg_path, repo_root=root, require_enabled=False)
    model_cfg = (
        json.loads(Path(model_config_path).read_text(encoding="utf-8"))
        if model_config_path
        else m_cfg_from_tcfg
    )

    tok_dir = Path(tokenizer_dir) if tokenizer_dir else (
        Path(t_cfg.tokenizer_dir) if Path(t_cfg.tokenizer_dir).is_absolute() else root / t_cfg.tokenizer_dir
    )
    shards_m = Path(tokenized_manifest) if tokenized_manifest else (
        Path(t_cfg.tokenized_manifest_path) if Path(t_cfg.tokenized_manifest_path).is_absolute() else root / t_cfg.tokenized_manifest_path
    )

    code = _check_code_readiness(root)
    data, used_dataset_ids = _check_data_readiness(
        tokenizer_dir=tok_dir,
        tokenized_manifest=shards_m,
        privacy_audit=Path(privacy_audit) if privacy_audit else None,
        dedup_manifest=Path(dedup_manifest) if dedup_manifest else None,
        language_report=Path(language_report) if language_report else None,
        model_cfg=model_cfg,
        expected_tokenizer_sha256=t_cfg.tokenizer_sha256,
    )
    rights = _check_rights_and_approvals(Path(registry_path), used_dataset_ids=used_dataset_ids)
    compute = _check_compute_readiness(
        root,
        t_cfg_path,
        compute_attestation_path=Path(compute_attestation) if compute_attestation else None,
        probe_gcloud=probe_gcloud,
    )

    owner_ok = bool(
        owner_launch_confirmed
        or compute["compute_attestation"].get("owner_launch_authorized")
    )
    all_ready = (
        code["status"] == "READY"
        and rights["status"] == "READY"
        and data["status"] == "READY"
        and compute["status"] == "READY"
        and owner_ok
    )
    launch_status = "READY_FOR_EXPLICIT_OWNER_LAUNCH" if all_ready else "BLOCKED"
    launch_blockers: list[str] = []
    if code["status"] != "READY":
        launch_blockers.append("code_readiness is BLOCKED")
    if rights["status"] != "READY":
        launch_blockers.append("rights_approval_readiness is BLOCKED")
    if data["status"] != "READY":
        launch_blockers.append("data_readiness is BLOCKED")
    if compute["status"] != "READY":
        launch_blockers.append("compute_readiness is BLOCKED")
    if not owner_ok:
        launch_blockers.append("Explicit owner launch authorization is missing")

    return {
        "project": "Invinox",
        "code_readiness": code,
        "rights_approval_readiness": rights,
        "data_readiness": data,
        "compute_readiness": compute,
        "full_pretraining_launch_readiness": {
            "status": launch_status,
            "owner_launch_confirmed": owner_ok,
            "blockers": launch_blockers,
            "note": (
                "Code readiness alone does NOT authorize real dataset ingestion or 3.087B pretraining."
                if launch_status == "BLOCKED"
                else "All code, rights, data, compute, and owner-launch gates are verified."
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Inspect Invinox 3.087B pretraining readiness.")
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    parser.add_argument("--training-config", default=str(ROOT / "configs" / "training" / "invinox_3b_pilot.json"))
    parser.add_argument("--tokenizer-dir")
    parser.add_argument("--tokenized-manifest")
    parser.add_argument("--privacy-audit")
    parser.add_argument("--dedup-manifest")
    parser.add_argument("--language-report")
    parser.add_argument("--compute-attestation")
    parser.add_argument("--owner-launch-confirmed", action="store_true")
    parser.add_argument("--probe-gcloud", action="store_true")
    parser.add_argument("--json-only", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()

    report = evaluate_training_readiness(
        registry_path=args.registry,
        training_config_path=args.training_config,
        tokenizer_dir=args.tokenizer_dir,
        tokenized_manifest=args.tokenized_manifest,
        privacy_audit=args.privacy_audit,
        dedup_manifest=args.dedup_manifest,
        language_report=args.language_report,
        compute_attestation=args.compute_attestation,
        owner_launch_confirmed=args.owner_launch_confirmed,
        probe_gcloud=args.probe_gcloud,
    )
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.json_only:
        print("=== INVINOX PRETRAINING READINESS REPORT ===")
        print(f"Code readiness:            {report['code_readiness']['status']}")
        print(
            f"Rights/approval readiness: {report['rights_approval_readiness']['status']} "
            f"({len(report['rights_approval_readiness']['approved_used_dataset_ids'])}/"
            f"{len(report['rights_approval_readiness']['used_dataset_ids'])} used approved; "
            f"{len(report['rights_approval_readiness']['approved_registry_dataset_ids'])}/"
            f"{report['rights_approval_readiness']['total_registered_datasets']} registry approved)"
        )
        print(f"Data readiness:            {report['data_readiness']['status']}")
        print(f"Compute readiness:         {report['compute_readiness']['status']}")
        print(f"FULL PRETRAINING LAUNCH:   {report['full_pretraining_launch_readiness']['status']}")
        print()

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
