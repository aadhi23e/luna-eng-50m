
import pytest

from luna_eng_50m.model import ModelConfig


def test_default_config():
    config = ModelConfig()

    assert config.vocab_size == 16384
    assert config.hidden_size == 512
    assert config.num_layers == 12
    assert config.num_heads == 8
    assert config.head_dim == 64
    assert config.max_seq_len == 1024


def test_invalid_head_dimension():
    with pytest.raises(ValueError):
        ModelConfig(hidden_size=510, num_heads=8)


def test_invalid_dropout():
    with pytest.raises(ValueError):
        ModelConfig(dropout=1.0)
