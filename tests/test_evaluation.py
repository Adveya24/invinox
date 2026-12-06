import json
import tempfile
import unittest
from pathlib import Path

import torch

from data.tokenized_shards import ShardBuilderConfig, build_tokenized_shards
from evaluation.harness import (
    BenchmarkExample,
    evaluate_multiple_choice_tasks,
    evaluate_perplexity_on_split,
)
from evaluation.metrics import compute_data_quality_report, verify_no_split_leakage
from model.transformer import InvinoxForCausalLM
from tokenizer.build import save_tokenizer_artifact, train_bpe


class EvaluationHarnessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_data_quality_report_leakage_check_and_model_harness(self):
        prep_m = self.root / "prep.json"
        priv_s = self.root / "priv.json"
        dedup_m = self.root / "dedup.json"
        lang_r = self.root / "lang.json"
        tok_r = self.root / "tok_eval.json"

        prep_m.write_text(json.dumps({"duplicates": 2, "malformed": 1, "rejected": 3}), encoding="utf-8")
        priv_s.write_text(json.dumps({"input_records": 20, "quarantined": 2, "total_findings": 5, "category_counts": {"email": 3, "secret": 2}}), encoding="utf-8")
        dedup_m.write_text(json.dumps({"exact_duplicates": 2, "near_duplicates_removed": 4, "cross_source_duplicate_clusters": 1, "malformed": 0}), encoding="utf-8")
        lang_r.write_text(json.dumps({"natural_tokens_per_language": {"en": 100, "hi": 50}, "natural_tokens_per_source": {"fineweb-edu": 100, "indiccorp-v2": 50}}), encoding="utf-8")
        tok_r.write_text(json.dumps({"fertility_by_category": {"en": {"tokens_per_word": 1.3}, "hi": {"tokens_per_word": 2.4}}}), encoding="utf-8")

        texts = [f"Synthetic held-out evaluation text sample {i} for perplexity testing." for i in range(16)]
        tok = train_bpe(texts * 5, vocab_size=384, min_frequency=2)
        tok_meta = save_tokenizer_artifact(tok, self.root / "tok", target_vocab_size=384)

        train_p = self.root / "train.jsonl"
        val_p = self.root / "validation.jsonl"
        test_p = self.root / "test.jsonl"
        train_p.write_text("\n".join(json.dumps({"text": t, "source": {"dataset_id": "fineweb-edu", "language": "en", "dedup_cluster_id": f"c:{i}"}}) for i, t in enumerate(texts[:8])) + "\n", encoding="utf-8")
        val_p.write_text("\n".join(json.dumps({"text": t, "source": {"dataset_id": "fineweb-edu", "language": "en", "dedup_cluster_id": f"c:{i+8}"}}) for i, t in enumerate(texts[8:12])) + "\n", encoding="utf-8")
        test_p.write_text("\n".join(json.dumps({"text": t, "source": {"dataset_id": "indiccorp-v2", "language": "hi", "dedup_cluster_id": f"c:{i+12}"}}) for i, t in enumerate(texts[12:])) + "\n", encoding="utf-8")

        leak = verify_no_split_leakage({"train": train_p, "validation": val_p, "test": test_p})
        self.assertTrue(leak["leakage_free"])

        # Introduce deliberate cross-split duplicate and verify detection.
        leaked_val = self.root / "leaked_val.jsonl"
        leaked_val.write_text(train_p.read_text(encoding="utf-8"), encoding="utf-8")
        bad_leak = verify_no_split_leakage({"train": train_p, "validation": leaked_val})
        self.assertFalse(bad_leak["leakage_free"])

        shards_dir = self.root / "shards"
        build_tokenized_shards(
            {"train": train_p, "validation": val_p, "test": test_p},
            shards_dir,
            tok,
            tokenizer_version=tok_meta["version"],
            tokenizer_sha256=tok_meta["tokenizer_sha256"],
            source_manifest_hashes={"fineweb-edu": "a" * 64},
            config=ShardBuilderConfig(sequence_length=16, max_tokens_per_shard=200),
        )
        dq = compute_data_quality_report(
            preparation_manifest=prep_m,
            privacy_summary=priv_s,
            dedup_manifest=dedup_m,
            language_report=lang_r,
            tokenizer_eval_report=tok_r,
            tokenized_manifest=shards_dir / "tokenized_manifest.json",
        )
        self.assertEqual(dq["near_duplicates_removed"], 4)
        self.assertEqual(dq["quarantine_rate"], 0.1)
        self.assertIn("hi", dq["token_fertility_by_language"])

        model_cfg = {
            "vocab_size": 384,
            "hidden_size": 32,
            "num_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "intermediate_size": 64,
            "max_sequence_length": 16,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": False,
            "use_bias": False,
        }
        model = InvinoxForCausalLM(model_cfg)
        with self.assertRaises(ValueError):
            evaluate_perplexity_on_split(model, shards_dir / "tokenized_manifest.json", split="train", model_config=model_cfg)

        ppl_res = evaluate_perplexity_on_split(
            model,
            shards_dir / "tokenized_manifest.json",
            split="validation",
            model_config=model_cfg,
            batch_size=1,
            expected_tokenizer_sha256=tok_meta["tokenizer_sha256"],
        )
        self.assertGreater(ppl_res["perplexity"], 1.0)
        self.assertGreater(ppl_res["tokens_evaluated"], 0)

        mc_res = evaluate_multiple_choice_tasks(
            model,
            tok,
            [
                BenchmarkExample("synthetic_qa", "2 + 2 =", (" 4", " 9"), 0),
                BenchmarkExample("synthetic_scam", "Share OTP?", (" No", " Yes"), 0),
            ],
            max_sequence_length=16,
        )
        self.assertEqual(mc_res["total_examples"], 2)
        self.assertIn("synthetic_qa", mc_res["per_task_accuracy"])


if __name__ == "__main__":
    unittest.main()
