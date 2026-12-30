
"""Causal self-attention using PyTorch SDPA."""

import torch
import torch.nn.functional as F
from torch import nn

from luna_eng_50m.model.config import ModelConfig
from luna_eng_50m.model.rope import RotaryEmbedding, apply_rope


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.qkv_proj = nn.Linear(
            config.hidden_size,
            3 * config.hidden_size,
            bias=False,
        )

        self.out_proj = nn.Linear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
        )

        self.rotary = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        qkv = self.qkv_proj(x)

        qkv = qkv.view(
            batch_size,
            seq_len,
            3,
            self.num_heads,
            self.head_dim,
        )

        q, k, v = qkv.unbind(dim=2)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self.rotary(q, seq_len)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        attention_output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=(
                self.dropout if self.training else 0.0
            ),
        )

        attention_output = attention_output.transpose(
            1,
            2,
        ).contiguous()

        attention_output = attention_output.view(
            batch_size,
            seq_len,
            self.hidden_size,
        )

        return self.out_proj(attention_output)
