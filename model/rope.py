import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()

        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head dimension")

        inv_freq = 1.0 / (
            theta ** (
                torch.arange(0, head_dim, 2, dtype=torch.float32)
                / head_dim
            )
        )

        self.register_buffer(
            "inv_freq", inv_freq, persistent=False
        )

    def forward(self, q, k):
        seq_len = q.shape[-2]

        positions = torch.arange(
            seq_len, device=q.device, dtype=torch.float32
        )

        freqs = torch.outer(positions, self.inv_freq)

        cos = freqs.cos()[None, None, :, :]
        sin = freqs.sin()[None, None, :, :]

        def apply_rope(x):
            original_dtype = x.dtype

            x = x.float().reshape(
                *x.shape[:-1], -1, 2
            )

            x1 = x[..., 0]
            x2 = x[..., 1]

            rotated = torch.stack(
                (
                    x1 * cos - x2 * sin,
                    x1 * sin + x2 * cos
                ),
                dim=-1
            )

            return rotated.flatten(-2).to(original_dtype)

        return apply_rope(q), apply_rope(k)
