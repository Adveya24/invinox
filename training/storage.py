"""Atomic checkpoint staging, integrity verification, rotation, and gated GCS sync."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from typing import Any

import numpy as np
import torch


GCS_CONFIRM_PHRASE = "AUTHORIZE GCS UPLOAD"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python_random": random.getstate(),
        "numpy_random": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python_random" in state:
        random.setstate(state["python_random"])
    if "numpy_random" in state:
        np.random.set_state(state["numpy_random"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])


class ObjectStorageBackend(ABC):
    """Pluggable remote checkpoint storage backend."""

    @abstractmethod
    def upload_directory(self, local_dir: Path, remote_prefix: str) -> list[str]:
        """Upload every file in ``local_dir`` under ``remote_prefix``."""

    @abstractmethod
    def download_directory(self, remote_prefix: str, local_dir: Path) -> list[str]:
        """Download checkpoint directory from ``remote_prefix`` into ``local_dir``."""

    @abstractmethod
    def delete_prefix(self, remote_prefix: str) -> None:
        """Delete an obsolete checkpoint prefix according to retention policy."""


class GatedGCSStorageBackend(ObjectStorageBackend):
    """Google Cloud Storage checkpoint backend with explicit runtime upload gate.

    Minimum required IAM role on ``gs://invinox-research-adveya24-2026``:
    ``roles/storage.objectUser`` for ``invinox-trainer@invinox.iam.gserviceaccount.com``.
    Never commits credentials and never uploads unless explicitly authorised.
    """

    def __init__(
        self,
        bucket_uri: str,
        *,
        allow_cloud_upload: bool = False,
        confirm_phrase: str = "",
        client_factory: Any = None,
    ) -> None:
        if not bucket_uri.startswith("gs://"):
            raise ValueError("bucket_uri must start with gs://")
        self.bucket_uri = bucket_uri.rstrip("/")
        self.bucket_name = self.bucket_uri[5:].split("/", 1)[0]
        self.allow_cloud_upload = allow_cloud_upload
        self.confirm_phrase = confirm_phrase
        self._client_factory = client_factory

    def _require_upload_authorized(self) -> None:
        if not self.allow_cloud_upload or self.confirm_phrase != GCS_CONFIRM_PHRASE:
            raise PermissionError(
                "Cloud checkpoint upload is disabled. Pass allow_cloud_upload=True and "
                f"confirm_phrase={GCS_CONFIRM_PHRASE!r} after verifying GCP billing/IAM."
            )

    def _get_bucket(self):
        if self._client_factory is not None:
            client = self._client_factory()
        else:
            from google.cloud import storage  # type: ignore

            client = storage.Client()
        return client.bucket(self.bucket_name)

    def upload_directory(self, local_dir: Path, remote_prefix: str) -> list[str]:
        self._require_upload_authorized()
        bucket = self._get_bucket()
        uploaded: list[str] = []
        for file_path in sorted(p for p in local_dir.iterdir() if p.is_file()):
            blob_name = f"{remote_prefix.strip('/')}/{file_path.name}"
            blob = bucket.blob(blob_name)
            blob.upload_from_filename(str(file_path))
            uploaded.append(f"gs://{self.bucket_name}/{blob_name}")
        return uploaded

    def download_directory(self, remote_prefix: str, local_dir: Path) -> list[str]:
        bucket = self._get_bucket()
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[str] = []
        prefix = remote_prefix.strip("/") + "/"
        for blob in bucket.list_blobs(prefix=prefix):
            name = blob.name[len(prefix):]
            if not name or "/" in name:
                continue
            target = local_dir / name
            tmp = target.with_name(target.name + ".partial")
            blob.download_to_filename(str(tmp))
            os.replace(tmp, target)
            downloaded.append(str(target))
        return downloaded

    def delete_prefix(self, remote_prefix: str) -> None:
        self._require_upload_authorized()
        bucket = self._get_bucket()
        prefix = remote_prefix.strip("/") + "/"
        for blob in bucket.list_blobs(prefix=prefix):
            blob.delete()


@dataclass(frozen=True)
class RetentionPolicy:
    keep_last_n: int = 3
    keep_best_k: int = 2

    def __post_init__(self) -> None:
        if self.keep_last_n < 1 or self.keep_best_k < 0:
            raise ValueError("Invalid checkpoint retention counts")


def save_checkpoint_atomic(
    checkpoint_root: str | Path,
    *,
    step: int,
    model_state: dict[str, Any],
    optimizer_state: dict[str, Any],
    scheduler_state: dict[str, Any] | None,
    scaler_state: dict[str, Any] | None,
    trainer_state: dict[str, Any],
    val_loss: float | None = None,
    model_config: dict[str, Any] | None = None,
) -> Path:
    """Stage a checkpoint directory atomically with per-file SHA-256 manifest."""
    root = Path(checkpoint_root)
    root.mkdir(parents=True, exist_ok=True)
    ckpt_name = f"step_{step:08d}"
    final_dir = root / ckpt_name
    stage_dir = root / f".{ckpt_name}.partial"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    if final_dir.exists():
        raise FileExistsError(f"Checkpoint directory already exists: {final_dir}")

    stage_dir.mkdir(parents=True, exist_ok=False)
    try:
        torch.save(model_state, stage_dir / "model.pt")
        torch.save(optimizer_state, stage_dir / "optimizer.pt")
        if scheduler_state is not None:
            torch.save(scheduler_state, stage_dir / "scheduler.pt")
        if scaler_state is not None:
            torch.save(scaler_state, stage_dir / "scaler.pt")
        torch.save(capture_rng_state(), stage_dir / "rng_state.pt")

        meta = {
            "step": step,
            "val_loss": val_loss,
            "trainer_state": trainer_state,
            "model_config": model_config,
        }
        (stage_dir / "trainer_state.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        file_hashes = {}
        for item in sorted(p for p in stage_dir.iterdir() if p.is_file()):
            file_hashes[item.name] = {
                "size_bytes": item.stat().st_size,
                "sha256": _sha256_file(item),
            }

        manifest = {
            "schema_version": 1,
            "checkpoint_name": ckpt_name,
            "step": step,
            "val_loss": val_loss,
            "files": file_hashes,
        }
        (stage_dir / "checkpoint_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.replace(stage_dir, final_dir)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    _update_pointers(root, ckpt_name, step, val_loss)
    return final_dir


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _update_pointers(root: Path, ckpt_name: str, step: int, val_loss: float | None) -> None:
    _write_json_atomic(
        root / "latest_checkpoint.json",
        {"checkpoint_name": ckpt_name, "step": step, "val_loss": val_loss},
    )
    if val_loss is not None:
        best_path = root / "best_checkpoint.json"
        update_best = True
        if best_path.is_file():
            existing = json.loads(best_path.read_text(encoding="utf-8"))
            if existing.get("val_loss") is not None and float(existing["val_loss"]) <= float(val_loss):
                update_best = False
        if update_best:
            _write_json_atomic(
                best_path,
                {"checkpoint_name": ckpt_name, "step": step, "val_loss": float(val_loss)},
            )


def verify_and_load_checkpoint(
    checkpoint_dir: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Verify every SHA-256 in ``checkpoint_manifest.json`` and load checkpoint tensors."""
    ckpt_dir = Path(checkpoint_dir)
    manifest_path = ckpt_dir / "checkpoint_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Malformed checkpoint_manifest.json")

    for name, info in files.items():
        fpath = ckpt_dir / name
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {fpath}")
        if fpath.stat().st_size != info["size_bytes"]:
            raise ValueError(f"Checkpoint byte size mismatch for {name}")
        if _sha256_file(fpath) != info["sha256"]:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {name}")

    trainer_meta = json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))
    payload: dict[str, Any] = {
        "step": int(manifest["step"]),
        "val_loss": manifest.get("val_loss"),
        "trainer_meta": trainer_meta,
        "model": torch.load(ckpt_dir / "model.pt", map_location=map_location, weights_only=True),
        "optimizer": torch.load(ckpt_dir / "optimizer.pt", map_location=map_location, weights_only=False),
        "scheduler": (
            torch.load(ckpt_dir / "scheduler.pt", map_location=map_location, weights_only=False)
            if (ckpt_dir / "scheduler.pt").is_file()
            else None
        ),
        "scaler": (
            torch.load(ckpt_dir / "scaler.pt", map_location=map_location, weights_only=False)
            if (ckpt_dir / "scaler.pt").is_file()
            else None
        ),
    }
    if restore_rng and (ckpt_dir / "rng_state.pt").is_file():
        rng_state = torch.load(ckpt_dir / "rng_state.pt", map_location="cpu", weights_only=False)
        restore_rng_state(rng_state)
        payload["rng_restored"] = True
    return payload


def apply_checkpoint_retention(
    checkpoint_root: str | Path,
    policy: RetentionPolicy,
    *,
    storage_backend: ObjectStorageBackend | None = None,
    remote_root_prefix: str = "checkpoints",
) -> list[str]:
    """Rotate old checkpoints locally (and remotely if authorised), keeping last N and best K."""
    root = Path(checkpoint_root)
    if not root.is_dir():
        return []

    ckpts: list[tuple[int, float | None, Path]] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or not sub.name.startswith("step_"):
            continue
        mpath = sub / "checkpoint_manifest.json"
        if not mpath.is_file():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        ckpts.append((int(m["step"]), m.get("val_loss"), sub))

    if not ckpts:
        return []

    keep_names: set[str] = set()
    by_step = sorted(ckpts, key=lambda x: x[0], reverse=True)
    for _, _, p in by_step[:policy.keep_last_n]:
        keep_names.add(p.name)

    with_val = [x for x in ckpts if x[1] is not None]
    by_val = sorted(with_val, key=lambda x: float(x[1]))  # type: ignore[arg-type]
    for _, _, p in by_val[:policy.keep_best_k]:
        keep_names.add(p.name)

    deleted: list[str] = []
    for _, _, p in ckpts:
        if p.name not in keep_names:
            shutil.rmtree(p)
            deleted.append(p.name)
            if storage_backend is not None:
                storage_backend.delete_prefix(f"{remote_root_prefix.strip('/')}/{p.name}")
    return deleted
