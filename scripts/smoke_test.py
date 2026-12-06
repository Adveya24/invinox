import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.transformer import InvinoxForCausalLM


def main():
    torch.manual_seed(42)

    # Small test configuration.
    # Same architecture, smaller dimensions.
    config = {
        "vocab_size": 128,
        "hidden_size": 64,
        "num_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "max_sequence_length": 32,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "use_bias": False
    }

    print("\n========== IN VINOX SMOKE TEST ==========")

    model = InvinoxForCausalLM(config)

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print("Miniature model parameters:", f"{parameter_count:,}")

    # Test 1: Forward pass
    input_ids = torch.randint(
        0, config["vocab_size"], (2, 16)
    )

    model.eval()

    with torch.no_grad():
        logits = model(input_ids)

    expected_shape = (2, 16, config["vocab_size"])

    assert logits.shape == expected_shape
    assert torch.isfinite(logits).all()

    print("Forward pass: PASSED")
    print("Output shape:", tuple(logits.shape))

    # Test 2: Causal attention
    altered_ids = input_ids.clone()

    altered_ids[:, 8:] = torch.randint(
        0, config["vocab_size"], (2, 8)
    )

    with torch.no_grad():
        original_logits = model(input_ids)
        altered_logits = model(altered_ids)

    assert torch.allclose(
        original_logits[:, :8],
        altered_logits[:, :8],
        atol=1e-5,
        rtol=1e-5
    )

    print("Causal attention: PASSED")

    # Test 3: Backpropagation
    model.train()

    logits = model(input_ids)

    targets = torch.randint(
        0, config["vocab_size"], input_ids.shape
    )

    loss = F.cross_entropy(
        logits.reshape(-1, config["vocab_size"]),
        targets.reshape(-1)
    )

    loss.backward()

    gradients = [
        p.grad for p in model.parameters()
        if p.requires_grad
    ]

    assert all(g is not None for g in gradients)
    assert all(torch.isfinite(g).all() for g in gradients)

    print("Training loss:", round(loss.item(), 5))
    print("Backpropagation: PASSED")

    print("\nALL IN VINOX SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
