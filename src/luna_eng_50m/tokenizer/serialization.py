
"""Save and load Luna tokenizer artifacts."""

import json
from pathlib import Path

from tokenizers import Tokenizer

from luna_eng_50m.tokenizer.special_tokens import (
    SPECIAL_TOKENS,
    VOCAB_SIZE,
)


def save_tokenizer(
    tokenizer: Tokenizer,
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = output_dir / "tokenizer.json"
    metadata_path = output_dir / "tokenizer_config.json"

    tokenizer.save(str(tokenizer_path))

    metadata = {
        "name": "luna-eng-50m-tokenizer",
        "type": "byte-level-bpe",
        "vocab_size": tokenizer.get_vocab_size(),
        "target_vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": SPECIAL_TOKENS,
        "model_max_length": 1024,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def load_tokenizer(
    tokenizer_path: str | Path,
) -> Tokenizer:
    return Tokenizer.from_file(str(tokenizer_path))
