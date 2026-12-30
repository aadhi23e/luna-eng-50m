
import torch

from luna_eng_50m.model import ModelConfig
from luna_eng_50m.model.attention import CausalSelfAttention


def test_attention_output_shape():
    config = ModelConfig()

    attention = CausalSelfAttention(config)

    x = torch.randn(2, 32, 512)

    output = attention(x)

    assert output.shape == (2, 32, 512)


def test_attention_output_is_finite():
    config = ModelConfig()

    attention = CausalSelfAttention(config)

    x = torch.randn(2, 32, 512)

    output = attention(x)

    assert torch.isfinite(output).all()


def test_attention_supports_full_context():
    config = ModelConfig()

    attention = CausalSelfAttention(config)

    x = torch.randn(1, 1024, 512)

    output = attention(x)

    assert output.shape == (1, 1024, 512)
