import torch
import torch.nn as nn

from model.norm import RMSNorm
from model.attention import GroupedQueryAttention
from model.mlp import SwiGLU


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        hidden = config["hidden_size"]
        use_bias = config.get("use_bias", False)

        self.attention_norm = RMSNorm(
            hidden, config["rms_norm_eps"]
        )

        self.attention = GroupedQueryAttention(
            hidden_size=hidden,
            num_attention_heads=config["num_attention_heads"],
            num_key_value_heads=config["num_key_value_heads"],
            head_dim=config["head_dim"],
            rope_theta=config["rope_theta"],
            use_bias=use_bias,
        )

        self.mlp_norm = RMSNorm(
            hidden, config["rms_norm_eps"]
        )

        self.mlp = SwiGLU(
            hidden_size=hidden,
            intermediate_size=config["intermediate_size"],
            use_bias=use_bias,
        )

    def forward(self, x):
        # Pre-normalization with residual connections.
        x = x + self.attention(
            self.attention_norm(x)
        )

        x = x + self.mlp(
            self.mlp_norm(x)
        )

        return x


class InvinoxForCausalLM(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config
        self.vocab_size = config["vocab_size"]
        self.max_seq_len = config["max_sequence_length"]

        hidden = config["hidden_size"]

        self.token_embeddings = nn.Embedding(
            self.vocab_size, hidden
        )

        self.layers = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config["num_layers"])
        ])

        self.final_norm = RMSNorm(
            hidden, config["rms_norm_eps"]
        )

        self.lm_head = nn.Linear(
            hidden,
            self.vocab_size,
            bias=config.get("use_bias", False)
        )

        self.apply(self._init_weights)

        if config.get("tie_word_embeddings", False):
            self.lm_head.weight = self.token_embeddings.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids):
        if input_ids.ndim != 2:
            raise ValueError("Expected input shape [batch, sequence]")

        if input_ids.shape[1] > self.max_seq_len:
            raise ValueError("Input exceeds configured context length")

        x = self.token_embeddings(input_ids)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)

        return self.lm_head(x)
