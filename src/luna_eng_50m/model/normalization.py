
"""RMSNorm implementation."""

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(
            dim=-1,
            keepdim=True,
        )

        scale = torch.rsqrt(variance + self.eps)

        return (
            x
            * scale.to(dtype=x.dtype)
            * self.weight.to(dtype=x.dtype)
        )
