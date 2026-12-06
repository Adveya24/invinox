import torch
import torch.nn as nn
import torch.nn.functional as F

from model.rope import RotaryEmbedding


class GroupedQueryAttention(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        rope_theta=10000.0,
        use_bias=False,
    ):
        super().__init__()

        if hidden_size != num_attention_heads * head_dim:
            raise ValueError("Invalid hidden size")

        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError("Invalid GQA configuration")

        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = head_dim
        self.groups = num_attention_heads // num_key_value_heads

        self.q_proj = nn.Linear(
            hidden_size, num_attention_heads * head_dim,
            bias=use_bias
        )

        self.k_proj = nn.Linear(
            hidden_size, num_key_value_heads * head_dim,
            bias=use_bias
        )

        self.v_proj = nn.Linear(
            hidden_size, num_key_value_heads * head_dim,
            bias=use_bias
        )

        self.o_proj = nn.Linear(
            hidden_size, hidden_size,
            bias=use_bias
        )

        self.rope = RotaryEmbedding(head_dim, rope_theta)

    def forward(self, x):
        batch, seq_len, hidden = x.shape

        q = self.q_proj(x).view(
            batch, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = self.k_proj(x).view(
            batch, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        v = self.v_proj(x).view(
            batch, seq_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        q, k = self.rope(q, k)

        k = k.repeat_interleave(self.groups, dim=1)
        v = v.repeat_interleave(self.groups, dim=1)

        output = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=0.0
        )

        output = output.transpose(1, 2).contiguous().view(
            batch, seq_len, hidden
        )

        return self.o_proj(output)
