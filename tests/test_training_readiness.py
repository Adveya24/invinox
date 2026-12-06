import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from data.deduplication import DedupConfig, deduplicate_jsonl_streams
from data.language_balancing import BalancingConfig, compute_language_balancing_report
from data.privacy import PrivacyConfig, screen_jsonl_stream
from data.tokenized_shards import ShardBuilderConfig, build_tokenized_shards
from scripts.training_readiness import evaluate_training_readiness
from tokenizer.build import save_tokenizer_artifact, train_bpe


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _approved_registry_entry(ds_id: str) -> dict:
    return {
        "id": ds_id,
        "name": ds_id,
        "status": "candidate",
        "license_review_status": "cleared",
        "license_review_note": "Synthetic test clearance",
        "license_evidence_url": "https://example.invalid/license",
        "acquisition_status": "acquired",
        "download_status": "acquired",
        "source_version_pin": "synthetic-v1",
        "source_file_selection": f"{ds_id}.jsonl",
        "files_manifest_uri": f"gs://example/{ds_id}/manifest.json",
        "files_manifest_sha256": "a" * 64,
        "ingestion_status": "ingested",
        "ingestion_manifest_sha256": "b" * 64,
        "processing_audit_note": "Privacy and dedup audit complete",
        "training_status": "approved",
        "training_approval_note": "Owner approved for synthetic test",
    }


def _unapproved_registry_entry(ds_id: str) -> dict:
    return {
        "id": ds_id,
        "name": ds_id,
        "status": "candidate",
        "license_review_status": "pending",
        "acquisition_status": "not_authorized",
        "download_status": "not_downloaded",
        "ingestion_status": "not_approved",
        "training_status": "not_approved",
    }


class TrainingReadinessGateTests(unittest.TestCase):
    def test_repo_readiness_is_code_ready_but_launch_blocked(self):
        repo_root = Path(__file__).resolve().parents[1]
        report = evaluate_training_readiness(repo_root=repo_root)

        self.assertEqual(report["code_readiness"]["status"], "READY")
        self.assertEqual(report["rights_approval_readiness"]["status"], "BLOCKED")
        self.assertEqual(report["rights_approval_readiness"]["approved_used_dataset_ids"], [])
        self.assertEqual(report["rights_approval_readiness"]["approved_registry_dataset_ids"], [])
        self.assertEqual(report["data_readiness"]["status"], "BLOCKED")
        self.assertEqual(report["compute_readiness"]["status"], "BLOCKED")
        self.assertEqual(report["full_pretraining_launch_readiness"]["status"], "BLOCKED")

    def test_fully_authorized_synthetic_subset_reports_ready_and_catches_tampering(self):
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canon = root / "canon.jsonl"
            docs = [
                {
                    "text": f"Educational paragraph {i} on physics and thermodynamics in English.",
                    "labels": {},
                    "source": {"dataset_id": "fineweb-edu", "record_id": f"fw-{i}", "language": "en"},
                }
                for i in range(40)
            ] + [
                {
                    "text": f"भारत में विज्ञान और गणित का इतिहास अत्यंत समृद्ध है भाग {i}।",
                    "labels": {},
                    "source": {"dataset_id": "indiccorp-v2", "record_id": f"in-{i}", "language": "hi"},
                }
                for i in range(20)
            ]
            canon.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\n", encoding="utf-8")

            priv_out = root / "screened.jsonl"
            priv_quar = root / "quar.jsonl"
            priv_aud = root / "audit.jsonl"
            priv_sum = screen_jsonl_stream(canon, priv_out, priv_quar, priv_aud, config=PrivacyConfig())
            priv_sum_path = root / "privacy_summary.json"
            priv_sum_path.write_text(json.dumps(priv_sum, indent=2) + "\n", encoding="utf-8")

            dedup_dir = root / "dedup"
            dedup_stats = deduplicate_jsonl_streams([priv_out], dedup_dir, config=DedupConfig())
            for sp in ("validation", "test"):
                sp_p = dedup_dir / f"{sp}.jsonl"
                if not sp_p.read_text(encoding="utf-8").strip():
                    lines = (dedup_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                    moved = lines.pop()
                    (dedup_dir / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
                    sp_p.write_text(moved + "\n", encoding="utf-8")
                    dedup_stats["split_counts"]["train"] -= 1
                    dedup_stats["split_counts"][sp] += 1
                    dedup_stats["output_sha256"][f"{sp}.jsonl"] = _sha256_file(sp_p)
                    dedup_stats["output_sha256"]["train.jsonl"] = _sha256_file(dedup_dir / "train.jsonl")
            Path(dedup_stats["manifest_path"]).write_text(json.dumps(dedup_stats, indent=2) + "\n", encoding="utf-8")

            lang_rep = compute_language_balancing_report(
                [dedup_dir / "train.jsonl", dedup_dir / "validation.jsonl", dedup_dir / "test.jsonl"],
                config=BalancingConfig(alpha=0.5),
            )
            lang_rep_path = root / "language_report.json"
            lang_rep_path.write_text(json.dumps(lang_rep, indent=2) + "\n", encoding="utf-8")

            tok = train_bpe([d["text"] for d in docs] * 4, vocab_size=512, min_frequency=2)
            tok_dir = root / "tok"
            tok_meta = save_tokenizer_artifact(tok, tok_dir, target_vocab_size=512)

            shards_dir = root / "shards"
            source_hashes = {
                "input:train": _sha256_file(dedup_dir / "train.jsonl"),
                "input:validation": _sha256_file(dedup_dir / "validation.jsonl"),
                "input:test": _sha256_file(dedup_dir / "test.jsonl"),
                "privacy_summary_sha256": _sha256_file(priv_sum_path),
                "dedup_manifest_sha256": _sha256_file(Path(dedup_stats["manifest_path"])),
                "language_report_sha256": _sha256_file(lang_rep_path),
            }
            build_tokenized_shards(
                {
                    "train": dedup_dir / "train.jsonl",
                    "validation": dedup_dir / "validation.jsonl",
                    "test": dedup_dir / "test.jsonl",
                },
                shards_dir,
                tok,
                tokenizer_version=tok_meta["version"],
                tokenizer_sha256=tok_meta["tokenizer_sha256"],
                source_manifest_hashes=source_hashes,
                config=ShardBuilderConfig(sequence_length=32, max_tokens_per_shard=2000, pad_final_remainder=True),
            )

            reg_path = root / "registry.json"
            reg_path.write_text(
                json.dumps({
                    "schema_version": 1,
                    "datasets": [
                        _approved_registry_entry("fineweb-edu"),
                        _approved_registry_entry("indiccorp-v2"),
                        _unapproved_registry_entry("wikipedia-dumps"),
                        _unapproved_registry_entry("phishing-email-curated"),
                        _unapproved_registry_entry("openstax"),
                    ],
                }),
                encoding="utf-8",
            )

            model_cfg_path = root / "model_tiny.json"
            model_cfg_path.write_text(
                json.dumps({
                    "model_name": "Invinox-Tiny-ReadyTest",
                    "vocab_size": 512,
                    "hidden_size": 64,
                    "num_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 16,
                    "intermediate_size": 128,
                    "max_sequence_length": 32,
                }),
                encoding="utf-8",
            )
            train_cfg = json.loads((repo_root / "configs" / "training" / "invinox_3b_pilot.json").read_text(encoding="utf-8"))
            train_cfg.update({
                "enabled": True,
                "approval_status": "approved",
                "model_config_path": str(model_cfg_path),
                "tokenizer_dir": str(tok_dir),
                "tokenizer_sha256": tok_meta["tokenizer_sha256"],
                "tokenized_manifest_path": str(shards_dir / "tokenized_manifest.json"),
                "sequence_length": 32,
                "world_size_target": 8,
            })
            train_cfg_path = root / "train_cfg.json"
            train_cfg_path.write_text(json.dumps(train_cfg), encoding="utf-8")

            att_path = root / "compute_attestation.json"
            att_path.write_text(
                json.dumps({
                    "schema_version": 1,
                    "project": "invinox",
                    "bucket": "gs://invinox-research-adveya24-2026",
                    "region": "ASIA-SOUTH1",
                    "service_account": "invinox-trainer@invinox.iam.gserviceaccount.com",
                    "iam_role": "roles/storage.objectUser",
                    "billing_verified": True,
                    "gpu_quota_verified": True,
                    "target_machine_type": "a2-ultragpu-8g",
                    "verified_world_size": 8,
                    "verified_mixed_precision": "bf16",
                    "verified_at": "2026-12-06T22:55:00Z",
                    "verified_by": "owner-test",
                    "owner_launch_authorized": True,
                }),
                encoding="utf-8",
            )

            ready_report = evaluate_training_readiness(
                repo_root=repo_root,
                registry_path=reg_path,
                training_config_path=train_cfg_path,
                privacy_audit=priv_sum_path,
                dedup_manifest=dedup_stats["manifest_path"],
                language_report=lang_rep_path,
                compute_attestation=att_path,
            )
            self.assertEqual(ready_report["code_readiness"]["status"], "READY")
            self.assertEqual(ready_report["rights_approval_readiness"]["status"], "READY")
            self.assertEqual(ready_report["data_readiness"]["status"], "READY")
            self.assertEqual(ready_report["compute_readiness"]["status"], "READY")
            self.assertEqual(ready_report["full_pretraining_launch_readiness"]["status"], "READY_FOR_EXPLICIT_OWNER_LAUNCH")

            # Tampering dedup output hash blocks data_readiness & launch!
            bad_dedup = dict(dedup_stats)
            bad_dedup["output_sha256"] = {**dedup_stats["output_sha256"], "train.jsonl": "0" * 64}
            Path(dedup_stats["manifest_path"]).write_text(json.dumps(bad_dedup), encoding="utf-8")
            tampered_report = evaluate_training_readiness(
                repo_root=repo_root,
                registry_path=reg_path,
                training_config_path=train_cfg_path,
                privacy_audit=priv_sum_path,
                dedup_manifest=dedup_stats["manifest_path"],
                language_report=lang_rep_path,
                compute_attestation=att_path,
            )
            self.assertEqual(tampered_report["data_readiness"]["status"], "BLOCKED")
            self.assertEqual(tampered_report["full_pretraining_launch_readiness"]["status"], "BLOCKED")

            # Unapproving one used dataset blocks rights_approval_readiness even if the other is approved!
            reg_path.write_text(
                json.dumps({
                    "schema_version": 1,
                    "datasets": [
                        _approved_registry_entry("fineweb-edu"),
                        _unapproved_registry_entry("indiccorp-v2"),
                    ],
                }),
                encoding="utf-8",
            )
            partial_rights = evaluate_training_readiness(
                repo_root=repo_root,
                registry_path=reg_path,
                training_config_path=train_cfg_path,
                privacy_audit=priv_sum_path,
                dedup_manifest=dedup_stats["manifest_path"],
                language_report=lang_rep_path,
                compute_attestation=att_path,
            )
            self.assertEqual(partial_rights["rights_approval_readiness"]["status"], "BLOCKED")
            self.assertIn("indiccorp-v2", partial_rights["rights_approval_readiness"]["unapproved_used_reasons"])


if __name__ == "__main__":
    unittest.main()
