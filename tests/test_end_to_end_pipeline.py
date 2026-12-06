import tempfile
import unittest
from pathlib import Path

from scripts.run_synthetic_e2e import run_synthetic_e2e_pipeline


class EndToEndPipelineTests(unittest.TestCase):
    def test_complete_synthetic_end_to_end_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = run_synthetic_e2e_pipeline(Path(tmp) / "e2e")

        self.assertEqual(report["pipeline_status"], "SYNTHETIC_E2E_PASSED")
        self.assertFalse(report["real_datasets_downloaded"])
        self.assertFalse(report["real_training_started"])
        self.assertTrue(report["unapproved_registry_blocked"])
        self.assertGreaterEqual(report["privacy_summary"]["redacted"], 1)
        self.assertGreaterEqual(report["privacy_summary"]["quarantined"], 1)
        self.assertGreaterEqual(report["dedup_stats"]["exact_duplicates"], 1)
        self.assertGreaterEqual(report["dedup_stats"]["near_duplicates_removed"], 1)
        self.assertGreaterEqual(report["dedup_stats"]["cross_source_duplicate_clusters"], 1)
        self.assertTrue(report["split_leakage"]["leakage_free"])
        self.assertEqual(report["language_balancing"]["hinglish_detected"], "hi-en")
        self.assertTrue(report["tokenizer"]["all_round_trips_passed"])
        self.assertTrue(report["dataloader_batch"]["causal_shift_verified"])
        self.assertEqual(report["checkpoint_roundtrip_step"], 0)
        self.assertEqual(report["sms_classifier_prep_accepted"], 2)


if __name__ == "__main__":
    unittest.main()
