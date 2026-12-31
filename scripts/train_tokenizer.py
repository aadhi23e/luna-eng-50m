
"""CLI for training the Luna byte-level BPE tokenizer."""

import argparse
from pathlib import Path
from collections.abc import Iterator

import yaml

from luna_eng_50m.tokenizer import (
    save_tokenizer,
    train_tokenizer,
)

import json


def iter_jsonl_texts(input_files: list[Path]) -> Iterator[str]:
    """Stream document text from processed JSONL files."""

    for path in input_files:
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                record = json.loads(line)
                text = record.get("text")

                if isinstance(text, str) and text.strip():
                    yield text

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Luna byte-level BPE tokenizer."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/tokenizer.yaml"),
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    return parser.parse_args()


def iter_text_files(
    input_dir: Path,
    extension: str = ".txt",
) -> Iterator[str]:
    """Yield nonempty text lines from UTF-8 files."""

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Corpus directory does not exist: {input_dir}"
        )

    files = sorted(input_dir.rglob(f"*{extension}"))

    if not files:
        raise FileNotFoundError(
            f"No {extension} files found in {input_dir}"
        )

    for file_path in files:
        with file_path.open(
            "r",
            encoding="utf-8",
            errors="strict",
        ) as file:
            for line in file:
                text = line.rstrip("\r\n")

                if text.strip():
                    yield text


def main() -> None:
    args = parse_args()

    config = yaml.safe_load(
        args.config.read_text(encoding="utf-8")
    )

    tokenizer_config = config["tokenizer"]
    training_config = config["training"]

    input_dir = args.input_dir or Path(
        training_config["input_directory"]
    )

    output_dir = args.output_dir or Path(
        training_config["output_directory"]
    )

    print("Training Luna byte-level BPE tokenizer")
    print(f"Corpus: {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Vocabulary: {tokenizer_config['vocab_size']:,}")

    tokenizer = train_tokenizer(
        texts = iter_jsonl_texts([
            Path("data/processed/train.jsonl"),
            Path("data/processed/validation.jsonl"),
        ]),
        output_path=output_dir / "tokenizer.json",
        vocab_size=tokenizer_config["vocab_size"],
        min_frequency=tokenizer_config["min_frequency"],
        show_progress=training_config["show_progress"],
    )

    save_tokenizer(
        tokenizer,
        output_dir,
    )

    print("\nTokenizer training completed.")
    print(f"Vocabulary size: {tokenizer.get_vocab_size():,}")
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    # python scripts/train_tokenizer.py \
    # --config configs/tokenizer.yaml \
    # --input-dir data/tokenizer_corpus \
    # --output-dir artifacts/tokenizer
    main()
