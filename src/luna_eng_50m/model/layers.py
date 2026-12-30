
"""Transformer block components."""

import torch
from torch import nn

from luna_eng_50m.model.attention import CausalSelfAttention
from luna_eng_50m.model.config import ModelConfig
from luna_eng_50m.model.normalization import RMSNorm


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.fc1 = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
        )

        self.fc2 = nn.Linear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
        )

        self.activation = nn.GELU()

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return self.dropout(x)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()

        self.attention_norm = RMSNorm(
            config.hidden_size,
            config.norm_eps,
        )

        self.attention = CausalSelfAttention(config)

        self.ffn_norm = RMSNorm(
            config.hidden_size,
            config.norm_eps,
        )

        self.feed_forward = FeedForward(config)

        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention_output = self.attention(
            self.attention_norm(x)
        )

        x = x + self.residual_dropout(attention_output)

        ffn_output = self.feed_forward(
            self.ffn_norm(x)
        )

        x = x + self.residual_dropout(ffn_output)

        return x
