
"""Rotary positional embeddings."""

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the two halves of the final dimension."""

    half = x.shape[-1] // 2

    first = x[..., :half]
    second = x[..., half:]

    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10_000.0,
    ) -> None:
        super().__init__()

        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even.")

        inv_freq = 1.0 / (
            theta
            ** (
                torch.arange(0, head_dim, 2).float()
                / head_dim
            )
        )

        positions = torch.arange(max_seq_len).float()

        frequencies = torch.outer(positions, inv_freq)

        embeddings = torch.cat(
            [frequencies, frequencies],
            dim=-1,
        )

        self.register_buffer(
            "cos_cached",
            embeddings.cos(),
            persistent=False,
        )

        self.register_buffer(
            "sin_cached",
            embeddings.sin(),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[0]:
            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"RoPE capacity {self.cos_cached.shape[0]}."
            )

        cos = self.cos_cached[:seq_len].to(
            device=x.device,
            dtype=x.dtype,
        )

        sin = self.sin_cached[:seq_len].to(
            device=x.device,
            dtype=x.dtype,
        )

        return cos[None, None, :, :], sin[None, None, :, :]


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    return (
        x * cos
        + rotate_half(x) * sin
    )
