"""Model perplexity evaluation and local benchmark harness for Invinox."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from model.transformer import InvinoxForCausalLM
from training.dataloader import build_dataloader


@dataclass(frozen=True)
class BenchmarkExample:
    task_name: str
    prompt: str
    choices: tuple[str, ...]
    expected_index: int


@torch.no_grad()
def evaluate_perplexity_on_split(
    model: InvinoxForCausalLM,
    manifest_path: str | Path,
    *,
    split: str,
    model_config: dict[str, Any],
    batch_size: int = 4,
    expected_tokenizer_sha256: str | None = None,
    device: torch.device | None = None,
    max_batches: int | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Evaluate held-out split loss, perplexity, throughput, and peak GPU memory."""
    if split not in {"validation", "test"}:
        raise ValueError("Held-out perplexity evaluation only allows 'validation' or 'test' splits")
    active_device = device or next(model.parameters()).device
    loader, _, _ = build_dataloader(
        manifest_path,
        split,
        model_config=model_config,
        batch_size=batch_size,
        expected_tokenizer_sha256=expected_tokenizer_sha256,
        shuffle=False,
        drop_last=False,
        verify_hashes=verify_hashes,
    )

    if active_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(active_device)

    model.eval()
    vocab_size = int(model_config["vocab_size"])
    total_loss = 0.0
    total_tokens = 0
    t0 = time.perf_counter()

    for idx, batch in enumerate(loader):
        if max_batches is not None and idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(active_device, non_blocking=True)
        labels = batch["labels"].to(active_device, non_blocking=True)
        logits = model(input_ids)
        loss_sum = F.cross_entropy(
            logits.float().reshape(-1, vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        valid = int((labels != -100).sum().item())
        total_loss += float(loss_sum.item())
        total_tokens += valid

    dt = max(1e-6, time.perf_counter() - t0)
    mean_loss = total_loss / max(total_tokens, 1)
    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated(active_device) / (1024**2), 2)
        if active_device.type == "cuda"
        else 0.0
    )
    return {
        "split": split,
        "loss": round(mean_loss, 6),
        "perplexity": round(math.exp(min(mean_loss, 20.0)), 4),
        "tokens_evaluated": total_tokens,
        "tokens_per_second": round(total_tokens / dt, 2),
        "peak_gpu_memory_mb": peak_mem_mb,
    }


@torch.no_grad()
def evaluate_multiple_choice_tasks(
    model: InvinoxForCausalLM,
    tokenizer: Tokenizer,
    examples: list[BenchmarkExample],
    *,
    max_sequence_length: int,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Score multiple-choice prompts by normalized continuation log-likelihood."""
    if not examples:
        raise ValueError("examples must be non-empty")
    active_device = device or next(model.parameters()).device
    model.eval()
    bos_id = tokenizer.token_to_id("<bos>")

    correct = 0
    per_task: dict[str, list[int]] = {}
    for ex in examples:
        prompt_ids = tokenizer.encode(ex.prompt, add_special_tokens=False).ids
        if bos_id is not None:
            prompt_ids = [bos_id] + prompt_ids

        choice_scores: list[float] = []
        for choice_text in ex.choices:
            choice_ids = tokenizer.encode(choice_text, add_special_tokens=False).ids
            if not choice_ids:
                choice_scores.append(float("-inf"))
                continue
            seq = (prompt_ids + choice_ids)[-max_sequence_length:]
            prefix_len = max(1, len(seq) - len(choice_ids))
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=active_device)
            tgt = torch.tensor([seq[1:]], dtype=torch.long, device=active_device)
            logits = model(inp)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            start_pos = max(0, prefix_len - 1)
            selected = log_probs[0, start_pos:, :].gather(1, tgt[0, start_pos:].unsqueeze(-1)).squeeze(-1)
            choice_scores.append(float(selected.mean().item()))

        pred = max(range(len(choice_scores)), key=lambda i: choice_scores[i])
        hit = 1 if pred == ex.expected_index else 0
        correct += hit
        per_task.setdefault(ex.task_name, []).append(hit)

    return {
        "total_examples": len(examples),
        "overall_accuracy": round(correct / len(examples), 4),
        "per_task_accuracy": {
            task: round(sum(vals) / len(vals), 4)
            for task, vals in sorted(per_task.items())
        },
        "note": "Harness mechanics result; benchmark capability claims require approved real checkpoints and external benchmarks.",
    }
