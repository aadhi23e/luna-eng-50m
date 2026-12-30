
import torch

from luna_eng_50m.model.rope import (
    RotaryEmbedding,
    apply_rope,
    rotate_half,
)


def test_rotate_half():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    output = rotate_half(x)

    expected = torch.tensor([[-3.0, -4.0, 1.0, 2.0]])

    assert torch.equal(output, expected)


def test_rotary_embedding_shapes():
    rope = RotaryEmbedding(
        head_dim=64,
        max_seq_len=1024,
    )

    x = torch.randn(2, 8, 32, 64)

    cos, sin = rope(x, seq_len=32)

    assert cos.shape == (1, 1, 32, 64)
    assert sin.shape == (1, 1, 32, 64)


def test_apply_rope_shape():
    rope = RotaryEmbedding(64, 1024)

    x = torch.randn(2, 8, 32, 64)

    cos, sin = rope(x, 32)

    output = apply_rope(x, cos, sin)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()
