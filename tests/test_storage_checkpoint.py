import json
import tempfile
import unittest
from pathlib import Path

import torch

from training.config import load_training_config
from training.storage import (
    GCS_CONFIRM_PHRASE,
    GatedGCSStorageBackend,
    RetentionPolicy,
    apply_checkpoint_retention,
    save_checkpoint_atomic,
    verify_and_load_checkpoint,
)


class _FakeBlob:
    def __init__(self, store: dict[str, bytes], name: str):
        self.store = store
        self.name = name

    def upload_from_filename(self, filename: str) -> None:
        self.store[self.name] = Path(filename).read_bytes()

    def download_to_filename(self, filename: str) -> None:
        Path(filename).write_bytes(self.store[self.name])

    def delete(self) -> None:
        self.store.pop(self.name, None)


class _FakeBucket:
    def __init__(self, store: dict[str, bytes]):
        self.store = store

    def blob(self, name: str) -> _FakeBlob:
        return _FakeBlob(self.store, name)

    def list_blobs(self, prefix: str = ""):
        return [_FakeBlob(self.store, k) for k in sorted(self.store) if k.startswith(prefix)]


class _FakeClient:
    def __init__(self, store: dict[str, bytes]):
        self.store = store

    def bucket(self, _name: str) -> _FakeBucket:
        return _FakeBucket(self.store)


class StorageAndConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_proposal_configs_validate_and_remain_disabled(self):
        repo_root = Path(__file__).resolve().parents[1]
        for fname in ("invinox_3b_pilot.json", "invinox_3b_baseline.json", "invinox_3b_longrun.json"):
            cfg_path = repo_root / "configs" / "training" / fname
            cfg, model_cfg = load_training_config(cfg_path, repo_root=repo_root, require_enabled=False)
            self.assertFalse(cfg.enabled)
            self.assertEqual(cfg.sequence_length, model_cfg["max_sequence_length"])
            with self.assertRaises(PermissionError):
                load_training_config(cfg_path, repo_root=repo_root, require_enabled=True)

    def test_atomic_checkpoint_integrity_rotation_and_gated_mock_gcs(self):
        ckpt_root = self.root / "ckpts"
        model = torch.nn.Linear(4, 4)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        saved_dirs = []
        for step, val_loss in ((10, 2.5), (20, 1.8), (30, 2.1), (40, 2.0)):
            with torch.no_grad():
                model.weight.fill_(float(step))
            d = save_checkpoint_atomic(
                ckpt_root,
                step=step,
                model_state=model.state_dict(),
                optimizer_state=opt.state_dict(),
                scheduler_state={"last_epoch": step},
                scaler_state=None,
                trainer_state={"tokens_seen": step * 100},
                val_loss=val_loss,
            )
            saved_dirs.append(d)

        latest = json.loads((ckpt_root / "latest_checkpoint.json").read_text(encoding="utf-8"))
        best = json.loads((ckpt_root / "best_checkpoint.json").read_text(encoding="utf-8"))
        self.assertEqual(latest["step"], 40)
        self.assertEqual(best["step"], 20)

        loaded = verify_and_load_checkpoint(saved_dirs[1])
        self.assertEqual(loaded["step"], 20)
        self.assertEqual(float(loaded["model"]["weight"][0, 0]), 20.0)

        # Ungated cloud upload must raise PermissionError.
        store: dict[str, bytes] = {}
        gated = GatedGCSStorageBackend(
            "gs://invinox-research-adveya24-2026",
            allow_cloud_upload=False,
            client_factory=lambda: _FakeClient(store),
        )
        with self.assertRaises(PermissionError):
            gated.upload_directory(saved_dirs[1], "pilot/step_00000020")
        self.assertEqual(store, {})

        # Authorised mock GCS upload + restore + retention cleanup.
        authed = GatedGCSStorageBackend(
            "gs://invinox-research-adveya24-2026",
            allow_cloud_upload=True,
            confirm_phrase=GCS_CONFIRM_PHRASE,
            client_factory=lambda: _FakeClient(store),
        )
        for d in saved_dirs:
            authed.upload_directory(d, f"pilot/{d.name}")
        self.assertGreater(len(store), 0)

        # Keep last 2 (30, 40) and best 1 (20) -> step 10 is rotated out locally and remotely.
        deleted = apply_checkpoint_retention(
            ckpt_root,
            RetentionPolicy(keep_last_n=2, keep_best_k=1),
            storage_backend=authed,
            remote_root_prefix="pilot",
        )
        self.assertEqual(deleted, ["step_00000010"])
        self.assertFalse((ckpt_root / "step_00000010").exists())
        self.assertTrue((ckpt_root / "step_00000020").exists())

        # Download step 20 from mock GCS and verify integrity.
        restored_dir = self.root / "restored_20"
        authed.download_directory("pilot/step_00000020", restored_dir)
        restored = verify_and_load_checkpoint(restored_dir)
        self.assertEqual(restored["step"], 20)

        # Tampering fails closed.
        with (restored_dir / "model.pt").open("ab") as fh:
            fh.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "byte size mismatch|SHA-256 mismatch"):
            verify_and_load_checkpoint(restored_dir)


if __name__ == "__main__":
    unittest.main()
