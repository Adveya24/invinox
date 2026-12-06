import json
from pathlib import Path


def count_parameters(config):
    vocab = config["vocab_size"]
    hidden = config["hidden_size"]
    layers = config["num_layers"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    ffn = config["intermediate_size"]

    assert hidden == heads * head_dim
    assert heads % kv_heads == 0

    kv_dim = kv_heads * head_dim

    # Token embeddings
    embeddings = vocab * hidden

    # GQA projections: Q, K, V, output
    attention_per_layer = (
        hidden * hidden
        + hidden * kv_dim
        + hidden * kv_dim
        + hidden * hidden
    )

    # SwiGLU: gate, up and down projections
    mlp_per_layer = 3 * hidden * ffn

    # Two RMSNorm scales per layer
    norms_per_layer = 2 * hidden

    # Final normalization
    final_norm = hidden

    # Untied language-model output projection
    output_head = (
        0 if config["tie_word_embeddings"]
        else vocab * hidden
    )

    components = {
        "Token embeddings": embeddings,
        "Attention projections": layers * attention_per_layer,
        "SwiGLU MLP": layers * mlp_per_layer,
        "Layer normalization": layers * norms_per_layer,
        "Final normalization": final_norm,
        "Output head": output_head,
    }

    total = sum(components.values())

    print("\nIN VINOX ARCHITECTURE REPORT")
    print("=" * 42)

    for name, count in components.items():
        print(f"{name:28} {count:>15,}")

    print("=" * 42)
    print(f"{'TOTAL PARAMETERS':28} {total:>15,}")
    print(f"\nModel size: {total / 1e9:.4f} billion parameters")

    return total


if __name__ == "__main__":
    config_path = Path("configs/invinox_3b.json")

    with config_path.open() as file:
        config = json.load(file)

    count_parameters(config)
