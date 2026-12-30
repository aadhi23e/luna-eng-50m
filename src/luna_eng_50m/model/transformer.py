
"""Luna English 50M decoder-only Transformer."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from luna_eng_50m.model.config import ModelConfig
from luna_eng_50m.model.layers import TransformerBlock
from luna_eng_50m.model.normalization import RMSNorm


class LunaEnglish50M(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()

        self.config = config or ModelConfig()

        self.token_embedding = nn.Embedding(
            self.config.vocab_size,
            self.config.hidden_size,
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(self.config)
                for _ in range(self.config.num_layers)
            ]
        )

        self.final_norm = RMSNorm(
            self.config.hidden_size,
            self.config.norm_eps,
        )

        self.apply(self._initialize_weights)

        # Scale residual projections after initialization.
        residual_std = 0.02 / math.sqrt(
            2 * self.config.num_layers
        )

        for block in self.blocks:
            nn.init.normal_(
                block.attention.out_proj.weight,
                mean=0.0,
                std=residual_std,
            )

            nn.init.normal_(
                block.feed_forward.fc2.weight,
                mean=0.0,
                std=residual_std,
            )

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch, sequence]."
            )

        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("Input exceeds maximum sequence length.")

        x = self.token_embedding(input_ids)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        # Tied output projection.
        logits = F.linear(
            x,
            self.token_embedding.weight,
        )

        loss = None

        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError(
                    "targets and input_ids must have matching shapes."
                )

            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size).float(),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return logits, loss

    @property
    def num_parameters(self) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
