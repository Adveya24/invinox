import unittest
from pathlib import Path

from scripts.training_readiness import evaluate_training_readiness


class TrainingReadinessGateTests(unittest.TestCase):
    def test_repo_readiness_is_code_ready_but_launch_blocked(self):
        repo_root = Path(__file__).resolve().parents[1]
        report = evaluate_training_readiness(repo_root=repo_root)

        self.assertEqual(report["code_readiness"]["status"], "READY")
        self.assertEqual(report["rights_approval_readiness"]["status"], "BLOCKED")
        self.assertEqual(report["rights_approval_readiness"]["approved_dataset_ids"], [])
        self.assertEqual(report["data_readiness"]["status"], "BLOCKED")
        self.assertEqual(report["compute_readiness"]["status"], "BLOCKED")
        self.assertEqual(report["full_pretraining_launch_readiness"]["status"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
