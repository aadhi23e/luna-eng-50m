
"""Configuration for the Luna English 50M Transformer."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 16_384
    hidden_size: int = 512
    num_layers: int = 12
    num_heads: int = 8
    intermediate_size: int = 2_048
    max_seq_len: int = 1_024

    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive.")

        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                "hidden_size must be divisible by num_heads."
            )

        head_dim = self.hidden_size // self.num_heads

        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head dimension.")

        if self.intermediate_size <= 0:
            raise ValueError("intermediate_size must be positive.")

        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive.")

        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive.")

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    def to_dict(self) -> dict:
        return asdict(self)
