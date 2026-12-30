
from luna_eng_50m.tokenizer.special_tokens import (
    SPECIAL_TOKENS,
    VOCAB_SIZE,
)


def test_special_token_count():
    assert len(SPECIAL_TOKENS) == 8


def test_special_tokens_are_unique():
    assert len(SPECIAL_TOKENS) == len(set(SPECIAL_TOKENS))


def test_target_vocabulary_size():
    assert VOCAB_SIZE == 16_384


def test_special_tokens_are_reserved():
    expected = {
        "<|pad|>",
        "<|bos|>",
        "<|eos|>",
        "<|unk|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|end|>",
    }

    assert set(SPECIAL_TOKENS) == expected
