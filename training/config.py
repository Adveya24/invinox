"""Versioned training configuration loader and validator for Invinox."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


VALID_OPTIMIZERS = {"adamw"}
VALID_SCHEDULERS = {"cosine"}
VALID_PRECISIONS = {"bf16", "fp16", "fp32"}
VALID_DISTRIBUTED_MODES = {"none", "ddp", "fsdp"}


@dataclass(frozen=True)
class TrainingConfig:
    config_name: str
    model_config_path: str
    tokenizer_dir: str
    tokenizer_sha256: str | None
    tokenized_manifest_path: str
    sequence_length: int
    micro_batch_size: int
    gradient_accumulation_steps: int
    world_size_target: int
    optimizer: str
    learning_rate: float
    min_learning_rate: float
    weight_decay: float
    beta1: float
    beta2: float
    grad_clip: float
    warmup_steps: int
    scheduler: str
    mixed_precision: str
    distributed_mode: str
    activation_checkpointing: bool
    checkpoint_interval: int
    eval_interval: int
    log_interval: int
    seed: int
    target_token_budget: int
    max_steps: int
    checkpoint_dir: str
    cloud_bucket: str
    cloud_region: str
    cloud_service_account: str
    enabled: bool = False
    approval_status: str = "pending_owner_authorization"
    notes: str = ""

    def global_batch_tokens(self) -> int:
        return (
            self.micro_batch_size
            * self.gradient_accumulation_steps
            * self.world_size_target
            * self.sequence_length
        )


def validate_training_config(
    raw: dict[str, Any],
    *,
    repo_root: str | Path = ".",
    require_enabled: bool = False,
) -> tuple[TrainingConfig, dict[str, Any]]:
    """Validate a versioned training configuration against the referenced model config."""
    root = Path(repo_root)
    required_keys = (
        "config_name",
        "model_config_path",
        "tokenizer_dir",
        "tokenized_manifest_path",
        "sequence_length",
        "micro_batch_size",
        "gradient_accumulation_steps",
        "world_size_target",
        "optimizer",
        "learning_rate",
        "min_learning_rate",
        "weight_decay",
        "beta1",
        "beta2",
        "grad_clip",
        "warmup_steps",
        "scheduler",
        "mixed_precision",
        "distributed_mode",
        "activation_checkpointing",
        "checkpoint_interval",
        "eval_interval",
        "log_interval",
        "seed",
        "target_token_budget",
        "max_steps",
        "checkpoint_dir",
        "cloud_bucket",
        "cloud_region",
        "cloud_service_account",
    )
    missing = [k for k in required_keys if k not in raw]
    if missing:
        raise ValueError("Training config missing required fields: " + ", ".join(missing))

    model_path = Path(raw["model_config_path"])
    if not model_path.is_absolute():
        model_path = root / model_path
    if not model_path.is_file():
        raise FileNotFoundError(f"Referenced model_config_path not found: {model_path}")
    model_cfg = json.loads(model_path.read_text(encoding="utf-8"))

    seq_len = int(raw["sequence_length"])
    if seq_len < 2 or seq_len > int(model_cfg["max_sequence_length"]):
        raise ValueError(
            f"sequence_length {seq_len} exceeds model max_sequence_length {model_cfg['max_sequence_length']}"
        )
    if int(raw["micro_batch_size"]) < 1 or int(raw["gradient_accumulation_steps"]) < 1 or int(raw["world_size_target"]) < 1:
        raise ValueError("Batch size, grad accumulation, and world_size_target must be >= 1")
    if raw["optimizer"] not in VALID_OPTIMIZERS:
        raise ValueError(f"Unsupported optimizer {raw['optimizer']!r}")
    if raw["scheduler"] not in VALID_SCHEDULERS:
        raise ValueError(f"Unsupported scheduler {raw['scheduler']!r}")
    if raw["mixed_precision"] not in VALID_PRECISIONS:
        raise ValueError(f"Unsupported mixed_precision {raw['mixed_precision']!r}")
    if raw["distributed_mode"] not in VALID_DISTRIBUTED_MODES:
        raise ValueError(f"Unsupported distributed_mode {raw['distributed_mode']!r}")

    lr = float(raw["learning_rate"])
    min_lr = float(raw["min_learning_rate"])
    if lr <= 0 or min_lr < 0 or min_lr > lr:
        raise ValueError("Invalid learning_rate / min_learning_rate bounds")
    if float(raw["grad_clip"]) <= 0:
        raise ValueError("grad_clip must be > 0")
    if int(raw["max_steps"]) < 1 or int(raw["target_token_budget"]) < 1:
        raise ValueError("max_steps and target_token_budget must be >= 1")
    if int(raw["checkpoint_interval"]) < 1 or int(raw["eval_interval"]) < 1:
        raise ValueError("checkpoint_interval and eval_interval must be >= 1")

    cfg = TrainingConfig(
        config_name=str(raw["config_name"]),
        model_config_path=str(raw["model_config_path"]),
        tokenizer_dir=str(raw["tokenizer_dir"]),
        tokenizer_sha256=raw.get("tokenizer_sha256"),
        tokenized_manifest_path=str(raw["tokenized_manifest_path"]),
        sequence_length=seq_len,
        micro_batch_size=int(raw["micro_batch_size"]),
        gradient_accumulation_steps=int(raw["gradient_accumulation_steps"]),
        world_size_target=int(raw["world_size_target"]),
        optimizer=str(raw["optimizer"]),
        learning_rate=lr,
        min_learning_rate=min_lr,
        weight_decay=float(raw["weight_decay"]),
        beta1=float(raw["beta1"]),
        beta2=float(raw["beta2"]),
        grad_clip=float(raw["grad_clip"]),
        warmup_steps=int(raw["warmup_steps"]),
        scheduler=str(raw["scheduler"]),
        mixed_precision=str(raw["mixed_precision"]),
        distributed_mode=str(raw["distributed_mode"]),
        activation_checkpointing=bool(raw["activation_checkpointing"]),
        checkpoint_interval=int(raw["checkpoint_interval"]),
        eval_interval=int(raw["eval_interval"]),
        log_interval=int(raw["log_interval"]),
        seed=int(raw["seed"]),
        target_token_budget=int(raw["target_token_budget"]),
        max_steps=int(raw["max_steps"]),
        checkpoint_dir=str(raw["checkpoint_dir"]),
        cloud_bucket=str(raw["cloud_bucket"]),
        cloud_region=str(raw["cloud_region"]),
        cloud_service_account=str(raw["cloud_service_account"]),
        enabled=bool(raw.get("enabled", False)),
        approval_status=str(raw.get("approval_status", "pending_owner_authorization")),
        notes=str(raw.get("notes", "")),
    )

    if require_enabled:
        if not cfg.enabled or cfg.approval_status != "approved":
            raise PermissionError(
                f"Training config '{cfg.config_name}' is disabled (enabled={cfg.enabled}, "
                f"approval_status={cfg.approval_status!r}). Owner authorization is required."
            )

    return cfg, model_cfg


def load_training_config(
    path: str | Path,
    *,
    repo_root: str | Path = ".",
    require_enabled: bool = False,
) -> tuple[TrainingConfig, dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_training_config(raw, repo_root=repo_root, require_enabled=require_enabled)


def training_config_to_dict(cfg: TrainingConfig) -> dict[str, Any]:
    return asdict(cfg)
