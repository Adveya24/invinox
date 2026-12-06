import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        use_bias: bool = False
    ):
        super().__init__()

        self.gate_proj = nn.Linear(
            hidden_size, intermediate_size, bias=use_bias
        )

        self.up_proj = nn.Linear(
            hidden_size, intermediate_size, bias=use_bias
        )

        self.down_proj = nn.Linear(
            intermediate_size, hidden_size, bias=use_bias
        )

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)

        return self.down_proj(gate * up)
