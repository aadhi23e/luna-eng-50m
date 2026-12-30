
import json

from luna_eng_50m.tokenizer import (
    LunaTokenizer,
    load_tokenizer,
    save_tokenizer,
    train_tokenizer,
)


def test_save_and_reload_tokenizer(tmp_path):
    texts = [
        f"English text sample number {i}."
        for i in range(500)
    ]

    tokenizer = train_tokenizer(
        texts=texts,
        output_path=tmp_path / "initial.json",
        vocab_size=512,
        min_frequency=1,
        show_progress=False,
    )

    output_dir = tmp_path / "tokenizer"

    save_tokenizer(
        tokenizer,
        output_dir,
    )

    loaded = load_tokenizer(
        output_dir / "tokenizer.json"
    )

    original_ids = tokenizer.encode(
        "Hello Luna!"
    ).ids

    loaded_ids = loaded.encode(
        "Hello Luna!"
    ).ids

    assert original_ids == loaded_ids


def test_metadata_is_saved(tmp_path):
    texts = [
        f"Training sample number {i}."
        for i in range(500)
    ]

    tokenizer = train_tokenizer(
        texts=texts,
        output_path=tmp_path / "initial.json",
        vocab_size=512,
        min_frequency=1,
        show_progress=False,
    )

    output_dir = tmp_path / "tokenizer"

    save_tokenizer(
        tokenizer,
        output_dir,
    )

    metadata_path = output_dir / "tokenizer_config.json"

    assert metadata_path.exists()

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    assert metadata["type"] == "byte-level-bpe"
    assert metadata["vocab_size"] == 512
    assert len(metadata["special_tokens"]) == 8


def test_wrapper_loads_saved_tokenizer(tmp_path):
    texts = [
        f"Sample text for tokenizer training {i}."
        for i in range(500)
    ]

    tokenizer = train_tokenizer(
        texts=texts,
        output_path=tmp_path / "tokenizer.json",
        vocab_size=512,
        min_frequency=1,
        show_progress=False,
    )

    save_tokenizer(
        tokenizer,
        tmp_path / "saved",
    )

    wrapper = LunaTokenizer.from_file(
        tmp_path / "saved" / "tokenizer.json"
    )

    assert wrapper.vocab_size == 512
    assert wrapper.decode(
        wrapper.encode("Hello Luna!")
    ) == "Hello Luna!"
