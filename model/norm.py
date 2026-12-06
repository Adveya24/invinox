import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_float = x.float()

        variance = x_float.pow(2).mean(
            dim=-1, keepdim=True
        )

        normalized = x_float * torch.rsqrt(
            variance + self.eps
        )

        return normalized.to(input_dtype) * self.weight.to(input_dtype)
