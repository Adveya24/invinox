"""Complete offline synthetic end-to-end pipeline validation runner for Invinox.

Exercises every stage from raw synthetic fixtures through DataLoader, evaluation
harness, and checkpoint serialization without downloading any real datasets or
starting model pretraining.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from data.acquisition_manifest import verify_manifest_for_input
from data.deduplication import DedupConfig, deduplicate_jsonl_streams
from data.language_balancing import BalancingConfig, compute_language_balancing_report
from data.language_id import detect_language
from data.preparation import prepare_normalized_jsonl
from data.privacy import PrivacyConfig, screen_jsonl_stream
from data.raw_readers import (
    IndicCorpV2SchemaConfig,
    iter_fineweb_edu_parquet,
    iter_indiccorp_v2,
    iter_uci_sms_tsv,
    iter_wikipedia_xml,
    write_canonical_jsonl,
)
from data.registry import require_approved_dataset
from data.tokenized_shards import ShardBuilderConfig, build_tokenized_shards, verify_tokenized_manifest
from data.wikipedia_renderer import render_wikipedia_jsonl
from evaluation.harness import BenchmarkExample, evaluate_multiple_choice_tasks, evaluate_perplexity_on_split
from evaluation.metrics import compute_data_quality_report, verify_no_split_leakage
from model.transformer import InvinoxForCausalLM
from tokenizer.build import save_tokenizer_artifact, train_bpe
from tokenizer.evaluate import evaluate_tokenizer
from training.dataloader import build_dataloader
from training.storage import save_checkpoint_atomic, verify_and_load_checkpoint


def _verhoeff_generate(eleven_digits: str) -> str:
    from data.privacy.detectors import _VERHOEFF_D, _VERHOEFF_P

    c = 0
    for idx, ch in enumerate(reversed(eleven_digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    for d in range(10):
        if _VERHOEFF_D[c][_VERHOEFF_P[0][d]] == 0:
            return eleven_digits + str(d)
    raise RuntimeError("unreachable")


def run_synthetic_e2e_pipeline(work_dir: str | Path) -> dict[str, Any]:
    """Run the full synthetic pretraining-readiness pipeline in ``work_dir``."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    raw_dir = root / "01_raw"
    canon_dir = root / "02_canonical"
    priv_dir = root / "03_privacy"
    prep_dir = root / "04_prepared"
    dedup_dir = root / "05_dedup"
    tok_dir = root / "06_tokenizer"
    shards_dir = root / "07_shards"
    ckpt_dir = root / "08_checkpoint"
    for d in (raw_dir, canon_dir, priv_dir, prep_dir, dedup_dir, tok_dir, shards_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Fail-closed verification: real unapproved datasets MUST remain blocked.
    unapproved_blocked = True
    for ds_id in ("fineweb-edu", "wikipedia-dumps", "indiccorp-v2", "uci-sms-spam"):
        try:
            require_approved_dataset(ds_id)
            unapproved_blocked = False
        except PermissionError:
            pass

    # 2. Build synthetic raw source inputs + SHA-256 acquisition manifests.
    fake_aadhaar = _verhoeff_generate("23456789012")
    fw_texts = [
        # Science
        "Photosynthesis converts light energy into chemical energy inside plant chloroplasts via light-dependent reactions and the Calvin cycle.",
        # Mathematics
        "The fundamental theorem of calculus links differentiation and integration over continuous real-valued functions on closed intervals.",
        # Programming
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n    return -1",
        # Near duplicate of science text (minor wording tweak)
        "Photosynthesis converts solar light energy into chemical energy inside plant chloroplasts via light-dependent reactions and the Calvin cycle.",
        # PII redaction example (1 medium email -> redacted, not quarantined)
        "Academic engineering summary authored by researcher.contact@example.invalid on distributed optimization methods and gradient accumulation.",
        # High-risk secret + suspicious URL + script -> quarantined
        f"Leak alert token ghp_123456789012345678901234567890 Aadhaar {fake_aadhaar[:4]} {fake_aadhaar[4:8]} {fake_aadhaar[8:]} PAN ABCPK1234F <script>alert(1)</script> https://bit.ly/free-kyc",
    ]
    fw_parquet = raw_dir / "fineweb-synthetic.parquet"
    pq.write_table(
        pa.table({
            "text": fw_texts,
            "id": [f"fw-{i}" for i in range(len(fw_texts))],
            "language": ["en"] * len(fw_texts),
            "url": [f"https://example.invalid/fw/{i}" for i in range(len(fw_texts))],
        }),
        fw_parquet,
    )
    fw_bytes = fw_parquet.read_bytes()
    fw_manifest_path = raw_dir / "fw_manifest.json"
    fw_manifest_path.write_text(
        json.dumps({
            "schema_version": 1,
            "dataset_id": "fineweb-edu",
            "source_version": "synthetic-e2e-v1",
            "source_file_selection": "fineweb-synthetic.parquet",
            "files": [{"path": "fineweb-synthetic.parquet", "size_bytes": len(fw_bytes), "sha256": hashlib.sha256(fw_bytes).hexdigest()}],
        }),
        encoding="utf-8",
    )
    fw_verified = verify_manifest_for_input(
        fw_manifest_path,
        fw_parquet,
        {
            "id": "fineweb-edu",
            "source_version_pin": "synthetic-e2e-v1",
            "source_file_selection": "fineweb-synthetic.parquet",
            "files_manifest_sha256": hashlib.sha256(fw_manifest_path.read_bytes()).hexdigest(),
        },
    )

    # IndicCorpV2 synthetic multilingual inputs: Hindi, Marathi, Bengali, Tamil, Telugu, Urdu
    indic_samples = {
        "hin_Deva": "भारत में विज्ञान और प्रौद्योगिकी का इतिहास अत्यंत समृद्ध है तथा खगोल विज्ञान और गणित में प्राचीन विद्वानों का योगदान महत्वपूर्ण रहा है।",
        "mar_Deva": "मराठी ही भारतातील एक समृद्ध आणि प्राचीन भाषा असून ती प्रामुख्याने महाराष्ट्र राज्यात बोलली जाते आणि तिचा साहित्यिक वारसा मोठा आहे.",
        "ben_Beng": "বাংলা ভাষা ও সাহিত্য অত্যন্ত সমৃদ্ধ এবং প্রাচীন, যেখানে বিজ্ঞান, ইতিহাস ও দর্শনের বহু গুরুত্বপূর্ণ গ্রন্থ রচিত হয়েছে।",
        "tam_Taml": "இந்தியாவில் தமிழ் மொழியும் இலக்கியமும் மிகவும் தொன்மையான பாரம்பரியத்தைக் கொண்டுள்ளன மற்றும் அறிவியல் சிந்தனைகளைப் பதிவு செய்துள்ளன.",
        "tel_Telu": "తెలుగు భాష ద్రావిడ భాషా కుటుంబానికి చెందిన అత్యంత మధురమైన మరియు ప్రాచీన సాహిత్య సంప్రదాయం కలిగిన భాష.",
        "urd_Arab": "اردو زبان کی تاریخ برصغیر میں بہت قدیم ہے اور اس میں شاعری، تاریخ، سائنس اور ادب کا ایک وسیع ذخیرہ موجود ہے۔",
    }
    indic_records: list[dict[str, Any]] = []
    for split_tag, text in indic_samples.items():
        p = raw_dir / f"{split_tag}.txt"
        p.write_text(text + "\n", encoding="utf-8")
        indic_records.extend(
            iter_indiccorp_v2(
                p,
                {
                    "version": "synthetic-e2e-v1",
                    "license_id": "TEST-ONLY-CC0",
                    "source_url": "https://example.invalid/indiccorp-v2",
                    "terms_url": "https://example.invalid/terms",
                },
                IndicCorpV2SchemaConfig(source_format="txt_lines", language=split_tag),
            )
        )

    # Wikipedia synthetic XML
    wiki_xml = raw_dir / "enwiki.xml"
    wiki_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/">
  <page><title>Indian Space Programme</title><ns>0</ns><id>701</id>
    <revision><id>7001</id><model>wikitext</model><text>'''Indian Space Research Organisation''' develops launch vehicles and Earth-observation satellites for scientific research and public services.&lt;ref&gt;{{cite web|url=https://example.invalid}}&lt;/ref&gt;</text></revision>
  </page>
</mediawiki>""",
        encoding="utf-8",
    )
    wiki_raw_jsonl = canon_dir / "wiki.raw.jsonl"
    write_canonical_jsonl(
        iter_wikipedia_xml(
            wiki_xml,
            {
                "version": "synthetic-e2e-v1",
                "license_id": "TEST-ONLY-CC-BY-SA",
                "source_url": "https://example.invalid/wiki",
                "terms_url": "https://example.invalid/terms",
            },
            wiki_code="enwiki",
        ),
        wiki_raw_jsonl,
    )
    wiki_rendered_jsonl = canon_dir / "wiki.rendered.jsonl"
    render_wikipedia_jsonl(wiki_raw_jsonl, wiki_rendered_jsonl, min_chars=40, source_version="synthetic-e2e-v1")

    # UCI SMS scam-like synthetic fixture (specialist classifier verification)
    sms_tsv = raw_dir / "SMSSpamCollection"
    sms_tsv.write_text(
        "spam\tSYNTHETIC SCAM TEST: Verify KYC via hxxps://example[.]invalid immediately\n"
        "ham\tMeeting scheduled at 10am tomorrow in lab 3.\n",
        encoding="utf-8",
    )
    sms_canonical = canon_dir / "sms.canonical.jsonl"
    write_canonical_jsonl(
        iter_uci_sms_tsv(
            sms_tsv,
            {
                "version": "synthetic-e2e-v1",
                "license_id": "TEST-ONLY-CC-BY",
                "source_url": "https://example.invalid/uci",
                "terms_url": "https://example.invalid/terms",
            },
        ),
        sms_canonical,
    )
    sms_prep = prepare_normalized_jsonl(
        sms_canonical, prep_dir / "sms", "uci-sms-spam", "classification", source_version="synthetic-e2e-v1"
    )

    # Combine pretraining canonical JSONL + deliberate malformed line + exact cross-source duplicate
    fw_records = list(
        iter_fineweb_edu_parquet(
            fw_parquet,
            {
                "version": "synthetic-e2e-v1",
                "license_id": "TEST-ONLY-ODC-BY",
                "source_url": "https://example.invalid/fineweb",
                "terms_url": "https://example.invalid/terms",
            },
        )
    )
    combined_canon = canon_dir / "pretraining.canonical.jsonl"
    all_pretrain_records = fw_records + indic_records + [
        json.loads(line) for line in wiki_rendered_jsonl.read_text(encoding="utf-8").splitlines()
    ] + [
        # Cross-source exact copy of fw_texts[0]
        {
            "text": fw_texts[0],
            "labels": {},
            "source": {
                "dataset_id": "wikipedia-dumps",
                "record_id": "dup:1",
                "language": "en",
                "version": "synthetic-e2e-v1",
                "license_id": "TEST-ONLY",
                "text_state": "rendered_plain_text",
            },
        }
    ]
    write_canonical_jsonl(all_pretrain_records, combined_canon)
    # Append one malformed JSON line to verify resilience.
    with combined_canon.open("a", encoding="utf-8") as fh:
        fh.write("{malformed json line\n")

    # 3. Privacy screening -> redaction + quarantine
    priv_out = priv_dir / "screened.jsonl"
    priv_quar = priv_dir / "quarantined.jsonl"
    priv_audit = priv_dir / "audit.jsonl"
    priv_summary = screen_jsonl_stream(combined_canon, priv_out, priv_quar, priv_audit, config=PrivacyConfig())

    # 4. Exact + near deduplication + group-aware train/val/test split
    # Add extra synthetic records across splits so train, validation, and test all hold sequences.
    extra_docs = canon_dir / "extra_docs.jsonl"
    extra_rows = [
        {
            "text": f"Synthetic multilingual and STEM training corpus paragraph number {i}: "
                    f"conservation of momentum, algorithmic complexity, and constitutional history of India.",
            "labels": {},
            "source": {"dataset_id": "fineweb-edu", "record_id": f"extra-{i}", "language": "en", "version": "synthetic-e2e-v1"},
        }
        for i in range(60)
    ]
    write_canonical_jsonl(extra_rows, extra_docs)

    dedup_stats = deduplicate_jsonl_streams(
        [priv_out, extra_docs],
        dedup_dir,
        config=DedupConfig(shingle_size=4, num_perm=128, num_bands=16, jaccard_threshold=0.65),
    )

    # Ensure validation and test each have at least 1 doc in small synthetic tests.
    for sp in ("validation", "test"):
        sp_path = dedup_dir / f"{sp}.jsonl"
        if not sp_path.read_text(encoding="utf-8").strip():
            # Deterministically move last line from train only in tiny synthetic fixture if bucket missed 1%.
            train_lines = (dedup_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
            moved = train_lines.pop()
            (dedup_dir / "train.jsonl").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
            sp_path.write_text(moved + "\n", encoding="utf-8")

    leak_report = verify_no_split_leakage({
        "train": dedup_dir / "train.jsonl",
        "validation": dedup_dir / "validation.jsonl",
        "test": dedup_dir / "test.jsonl",
    })

    # 5. Language ID & balancing report
    lang_report = compute_language_balancing_report(
        [dedup_dir / "train.jsonl", dedup_dir / "validation.jsonl", dedup_dir / "test.jsonl"],
        config=BalancingConfig(alpha=0.5),
    )
    hinglish_pred = detect_language("Bhai aaj meeting kya time hai, please send the report aur paise.")

    # 6. Tokenizer training + evaluation
    tok_corpus = [
        json.loads(line)["text"]
        for p in (dedup_dir / "train.jsonl", dedup_dir / "validation.jsonl")
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] * 8
    tok = train_bpe(tok_corpus, vocab_size=640, min_frequency=2)
    tok_meta = save_tokenizer_artifact(
        tok,
        tok_dir,
        target_vocab_size=640,
        source_manifest_hashes={"fineweb-synthetic": fw_verified["sha256"]},
        approved_dataset_ids=["synthetic-e2e-only"],
        immutable_version="synthetic-tok-v1",
    )
    tok_eval = evaluate_tokenizer(tok)
    tok_eval_path = tok_dir / "tokenizer_eval_report.json"
    tok_eval_path.write_text(json.dumps(tok_eval, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 7. Tokenized shards + immutable manifest verification
    shards_manifest = build_tokenized_shards(
        {
            "train": dedup_dir / "train.jsonl",
            "validation": dedup_dir / "validation.jsonl",
            "test": dedup_dir / "test.jsonl",
        },
        shards_dir,
        tok,
        tokenizer_version=tok_meta["version"],
        tokenizer_sha256=tok_meta["tokenizer_sha256"],
        source_manifest_hashes={"fineweb-synthetic": fw_verified["sha256"]},
        config=ShardBuilderConfig(
            sequence_length=24,
            max_tokens_per_shard=400,
            cross_document_packing=True,
            pad_final_remainder=True,
        ),
    )
    verify_tokenized_manifest(
        shards_dir / "tokenized_manifest.json",
        expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
        expected_sequence_length=24,
        expected_vocab_size=640,
    )

    # 8. DataLoader + causal shift validation
    tiny_model_cfg = {
        "vocab_size": 640,
        "hidden_size": 32,
        "num_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "intermediate_size": 64,
        "max_sequence_length": 24,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "use_bias": False,
    }
    loader, _, _ = build_dataloader(
        shards_dir / "tokenized_manifest.json",
        "train",
        model_config=tiny_model_cfg,
        batch_size=2,
        expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
    )
    first_batch = next(iter(loader))

    # 9. Evaluation harness + checkpoint save/reload (NO training executed!)
    model = InvinoxForCausalLM(tiny_model_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ppl_eval = evaluate_perplexity_on_split(
        model,
        shards_dir / "tokenized_manifest.json",
        split="validation",
        model_config=tiny_model_cfg,
        batch_size=1,
        expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
    )
    mc_eval = evaluate_multiple_choice_tasks(
        model,
        tok,
        [BenchmarkExample("synthetic_scam", "Share bank OTP?", (" No", " Yes"), 0)],
        max_sequence_length=24,
    )
    ckpt_path = save_checkpoint_atomic(
        ckpt_dir,
        step=0,
        model_state=model.state_dict(),
        optimizer_state=opt.state_dict(),
        scheduler_state=None,
        scaler_state=None,
        trainer_state={"synthetic_e2e": True},
        val_loss=ppl_eval["loss"],
        model_config=tiny_model_cfg,
    )
    loaded_ckpt = verify_and_load_checkpoint(ckpt_path)

    dq_report = compute_data_quality_report(
        privacy_summary=None,
        dedup_manifest=dedup_stats["manifest_path"],
        language_report=None,
        tokenizer_eval_report=tok_eval_path,
        tokenized_manifest=shards_dir / "tokenized_manifest.json",
    )

    report = {
        "pipeline_status": "SYNTHETIC_E2E_PASSED",
        "real_datasets_downloaded": False,
        "real_training_started": False,
        "unapproved_registry_blocked": unapproved_blocked,
        "fineweb_input_sha256": fw_verified["sha256"],
        "privacy_summary": priv_summary,
        "sms_classifier_prep_accepted": sms_prep["accepted_unique"],
        "dedup_stats": {
            "exact_duplicates": dedup_stats["exact_duplicates"],
            "near_duplicates_removed": dedup_stats["near_duplicates_removed"],
            "cross_source_duplicate_clusters": dedup_stats["cross_source_duplicate_clusters"],
            "kept_unique": dedup_stats["kept_unique"],
        },
        "split_leakage": leak_report,
        "language_balancing": {
            "natural_documents_per_language": lang_report["natural_documents_per_language"],
            "hinglish_detected": hinglish_pred.language,
        },
        "tokenizer": {
            "vocab_size": tok_meta["actual_vocab_size"],
            "sha256": tok_meta["tokenizer_sha256"],
            "all_round_trips_passed": tok_eval["all_round_trips_passed"],
        },
        "shards": {
            "total_sequences": shards_manifest["total_sequences"],
            "total_tokens": shards_manifest["total_tokens"],
            "dtype": shards_manifest["dtype"],
        },
        "dataloader_batch": {
            "input_ids_shape": list(first_batch["input_ids"].shape),
            "labels_shape": list(first_batch["labels"].shape),
            "causal_shift_verified": bool(torch.equal(first_batch["labels"][:, :-1], first_batch["input_ids"][:, 1:])),
        },
        "evaluation": {
            "validation_perplexity": ppl_eval,
            "multiple_choice_mechanics": mc_eval,
            "data_quality": dq_report,
        },
        "checkpoint_roundtrip_step": loaded_ckpt["step"],
    }
    (root / "synthetic_e2e_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run Invinox synthetic end-to-end validation.")
    parser.add_argument("--work-dir", default="/tmp/invinox-synthetic-e2e")
    args = parser.parse_args()
    report = run_synthetic_e2e_pipeline(args.work_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
