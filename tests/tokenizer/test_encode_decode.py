
import pytest

from luna_eng_50m.tokenizer import (
    LunaTokenizer,
    train_tokenizer,
)


@pytest.fixture
def trained_tokenizer(tmp_path):
    texts = [
        (
            f"Document number {i}. "
            f"English language model training example {i}. "
            f"Python programming and machine learning."
        )
        for i in range(500)
    ]

    path = tmp_path / "tokenizer.json"

    train_tokenizer(
        texts=texts,
        output_path=path,
        vocab_size=512,
        min_frequency=1,
        show_progress=False,
    )

    return LunaTokenizer.from_file(path)


def test_encode_returns_token_ids(trained_tokenizer):
    ids = trained_tokenizer.encode(
        "Hello, Luna!"
    )

    assert isinstance(ids, list)
    assert len(ids) > 0
    assert all(isinstance(token_id, int) for token_id in ids)


@pytest.mark.parametrize(
    "text",
    [
        "Hello, world!",
        "This is an English language model.",
        "Numbers: 123456789 and 3.1415926535",
        "URL: https://example.com/path?q=hello",
        "Code: def hello(name): return f'Hello {name}'",
        "Multiple     spaces and\ttabs.",
        "Unicode: café naïve résumé",
        "Symbols: @#$%^&*()[]{}<>",
        "Line one\nLine two\nLine three",
        "Emoji: 🚀 🌍 🤖",
    ],
)
def test_encode_decode_round_trip(
    trained_tokenizer,
    text,
):
    token_ids = trained_tokenizer.encode(text)

    decoded = trained_tokenizer.decode(token_ids)

    assert decoded == text


def test_special_token_ids_exist(trained_tokenizer):
    assert trained_tokenizer.pad_token_id is not None
    assert trained_tokenizer.bos_token_id is not None
    assert trained_tokenizer.eos_token_id is not None
    assert trained_tokenizer.unk_token_id is not None
    assert trained_tokenizer.system_token_id is not None
    assert trained_tokenizer.user_token_id is not None
    assert trained_tokenizer.assistant_token_id is not None
    assert trained_tokenizer.end_token_id is not None


def test_special_tokens_are_recognized(trained_tokenizer):
    ids = trained_tokenizer.encode(
        "<|user|>Hello<|end|>"
    )

    assert ids[0] == trained_tokenizer.user_token_id
    assert ids[-1] == trained_tokenizer.end_token_id


def test_encode_batch(trained_tokenizer):
    texts = [
        "Hello",
        "World",
        "Luna English 50M",
    ]

    results = trained_tokenizer.encode_batch(texts)

    assert len(results) == len(texts)
    assert all(isinstance(item, list) for item in results)
