"""Synthetic training smoke test for Invinox.

This is an engineering test only. It does not train language knowledge
and must never be presented as real Invinox pretraining.
"""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from model.transformer import InvinoxForCausalLM


def make_batch(batch_size, sequence_length, device, pattern_length, starts=None):
    if starts is None:
        starts = torch.randint(
            0, 100_000, (batch_size, 1), device=device
        )
    else:
        starts = starts.to(device=device, dtype=torch.long).view(batch_size, 1)

    positions = starts + torch.arange(
        sequence_length + 1, device=device
    ).view(1, -1)

    # Predictable repeating token cycle; reserved for mechanics testing.
    tokens = (positions % pattern_length) + 1
    return tokens[:, :-1].long(), tokens[:, 1:].long()


@torch.no_grad()
def evaluate(model, config, device, batch_size, sequence_length, pattern_length, use_amp):
    model.eval()
    losses = []

    # Multiple deterministic offsets test the same simple periodic rule.
    for offset in range(5):
        starts = torch.arange(batch_size, device=device) + offset * 97
        input_ids, targets = make_batch(
            batch_size, sequence_length, device, pattern_length, starts
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp,
        ):
            logits = model(input_ids)

        loss = F.cross_entropy(
            logits.float().reshape(-1, config["vocab_size"]),
            targets.reshape(-1),
        )
        losses.append(loss.item())

    model.train()
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser(
        description="Run an Invinox synthetic training mechanics test."
    )
    parser.add_argument("--config", default="configs/invinox_tiny.json")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--pattern-length", type=int, default=16)
    parser.add_argument("--output-dir", default="/content/invinox-smoke-output")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1 or args.sequence_length < 2:
        raise ValueError("Steps, batch size and sequence length must be positive.")

    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    if args.sequence_length > config["max_sequence_length"]:
        raise ValueError("Sequence length exceeds model configuration.")
    if args.pattern_length >= config["vocab_size"]:
        raise ValueError("Pattern length must be smaller than vocabulary size.")

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    use_cuda = torch.cuda.is_available()
    if args.require_cuda and not use_cuda:
        raise RuntimeError("CUDA was required, but no CUDA device is available.")

    device = torch.device("cuda" if use_cuda else "cpu")
    use_amp = use_cuda  # T4 uses FP16 autocast; no BF16 assumption.

    model = InvinoxForCausalLM(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.1,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def lr_multiplier(step):
        if args.warmup_steps > 0 and step < args.warmup_steps:
            return float(step + 1) / float(args.warmup_steps)
        remaining = max(1, args.steps - args.warmup_steps)
        progress = min(1.0, max(0.0, (step - args.warmup_steps) / remaining))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lr_multiplier
    )

    initial_val = evaluate(
        model, config, device, args.batch_size, args.sequence_length,
        args.pattern_length, use_amp
    )

    print("IN VINOX SYNTHETIC TRAINING TEST")
    print("Device:", device)
    if use_cuda:
        print("GPU:", torch.cuda.get_device_name(0))
        print("GPU memory:", round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
        ), "GiB")
        print("Precision: FP16 autocast + GradScaler")
    else:
        print("Precision: FP32")
    print("Model parameters:", sum(p.numel() for p in model.parameters()))
    print("Initial validation loss:", round(initial_val, 6))

    model.train()
    for step in range(args.steps):
        input_ids, targets = make_batch(
            args.batch_size, args.sequence_length, device,
            args.pattern_length
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp,
        ):
            logits = model(input_ids)

        loss = F.cross_entropy(
            logits.float().reshape(-1, config["vocab_size"]),
            targets.reshape(-1),
        )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step + 1}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm at step {step + 1}")

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if (step + 1) % 25 == 0 or step == 0:
            print(
                f"step {step + 1:4d}/{args.steps} | "
                f"loss {loss.item():.5f} | "
                f"grad_norm {float(grad_norm):.4f} | "
                f"lr {scheduler.get_last_lr()[0]:.7f}"
            )

    final_val = evaluate(
        model, config, device, args.batch_size, args.sequence_length,
        args.pattern_length, use_amp
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "synthetic-smoke-checkpoint.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": args.steps,
            "config": config,
            "test_type": "synthetic_periodic_token_mechanics_only",
        },
        checkpoint_path,
    )

    summary = {
        "test_type": "synthetic_periodic_token_mechanics_only",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if use_cuda else None,
        "steps": args.steps,
        "tokens_processed": args.steps * args.batch_size * args.sequence_length,
        "initial_validation_loss": initial_val,
        "final_validation_loss": final_val,
        "validation_loss_decreased": final_val < initial_val,
        "checkpoint": str(checkpoint_path),
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\nInitial validation loss:", round(initial_val, 6))
    print("Final validation loss:  ", round(final_val, 6))
    print("Validation loss decreased:", final_val < initial_val)
    print("Checkpoint:", checkpoint_path)
    print("\nSYNTHETIC TRAINING MECHANICS TEST COMPLETE")
    print("This is NOT real language-model pretraining.")


if __name__ == "__main__":
    main()
