
"""Stream JSONL documents into resumable uint16 token shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(state, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def encode_split(
    input_path: Path,
    output_dir: Path,
    tokenizer: Tokenizer,
    tokenizer_hash: str,
    *,
    batch_size: int = 256,
    shard_tokens: int = 50_000_000,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "checkpoint.json"
    metadata_path = output_dir / "metadata.json"

    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("Tokenizer does not contain <|eos|>.")

    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > 65536:
        raise ValueError("uint16 cannot represent this vocabulary.")

    if checkpoint_path.exists():
        state = json.loads(checkpoint_path.read_text(encoding="utf-8"))

        if state["tokenizer_hash"] != tokenizer_hash:
            raise ValueError("Tokenizer changed since checkpoint.")
        if state["input_path"] != str(input_path.resolve()):
            raise ValueError("Checkpoint belongs to another input.")
        if state["input_hash"] != fingerprint(input_path):
            raise ValueError("Input JSONL changed since checkpoint.")
        if state["batch_size"] != batch_size:
            raise ValueError("Batch size changed since checkpoint.")
        if state["shard_tokens"] != shard_tokens:
            raise ValueError("Shard size changed since checkpoint.")

        input_offset = state["input_offset"]
        documents = state["documents"]
        total_tokens = state["total_tokens"]
        shard_index = state["shard_index"]
        shard_count = state["shard_count"]
        shard_bytes = state["shard_bytes"]

        shard_path = output_dir / f"shard_{shard_index:05d}.bin"

        if shard_path.exists():
            with shard_path.open("r+b") as file:
                file.truncate(shard_bytes)
        elif shard_bytes:
            raise FileNotFoundError(
                f"Checkpoint shard is missing: {shard_path}"
            )

    else:
        input_offset = 0
        documents = 0
        total_tokens = 0
        shard_index = 0
        shard_count = 0
        shard_bytes = 0

        state = {
            "input_path": str(input_path.resolve()),
            "input_hash": fingerprint(input_path),
            "tokenizer_hash": tokenizer_hash,
            "batch_size": batch_size,
            "shard_tokens": shard_tokens,
            "input_offset": 0,
            "documents": 0,
            "total_tokens": 0,
            "shard_index": 0,
            "shard_count": 0,
            "shard_bytes": 0,
        }

    def write_tokens(ids: list[int]) -> None:
        nonlocal shard_index, shard_count
        nonlocal shard_bytes, total_tokens

        position = 0

        while position < len(ids):
            if shard_count >= shard_tokens:
                shard_index += 1
                shard_count = 0
                shard_bytes = 0

            available = shard_tokens - shard_count
            chunk = ids[position:position + available]

            shard_path = output_dir / f"shard_{shard_index:05d}.bin"

            array = np.asarray(chunk, dtype=np.uint16)

            mode = "ab" if shard_bytes else "wb"
            with shard_path.open(mode) as file:
                array.tofile(file)
                file.flush()
                os.fsync(file.fileno())

            written_bytes = array.nbytes
            shard_bytes += written_bytes
            shard_count += len(chunk)
            total_tokens += len(chunk)
            position += len(chunk)

    with input_path.open("rb") as source:
        source.seek(input_offset)

        batch: list[tuple[int, str]] = []

        def process_batch(items: list[tuple[int, str]]) -> None:
            nonlocal documents, input_offset

            if not items:
                return

            texts = [text for _, text in items]
            encodings = tokenizer.encode_batch(
                texts,
                add_special_tokens=False,
            )

            for (_, _), encoding in zip(items, encodings):
                ids = encoding.ids + [eos_id]
                write_tokens(ids)
                documents += 1

            input_offset = items[-1][0]
            save_checkpoint(
                checkpoint_path,
                {
                    "input_path": str(input_path.resolve()),
                    "input_hash": state["input_hash"],
                    "tokenizer_hash": tokenizer_hash,
                    "batch_size": batch_size,
                    "shard_tokens": shard_tokens,
                    "input_offset": input_offset,
                    "documents": documents,
                    "total_tokens": total_tokens,
                    "shard_index": shard_index,
                    "shard_count": shard_count,
                    "shard_bytes": shard_bytes,
                },
            )

        while True:
            line = source.readline()

            if not line:
                break

            next_offset = source.tell()

            if not line.strip():
                input_offset = next_offset
                continue

            record = json.loads(line)
            text = record.get("text")

            if not isinstance(text, str) or not text.strip():
                input_offset = next_offset
                continue

            batch.append((next_offset, text))

            if len(batch) >= batch_size:
                process_batch(batch)
                batch.clear()

        process_batch(batch)

        # Commit trailing empty lines as well.
        input_offset = source.tell()

    save_checkpoint(
        checkpoint_path,
        {
            "input_path": str(input_path.resolve()),
            "input_hash": state["input_hash"],
            "tokenizer_hash": tokenizer_hash,
            "batch_size": batch_size,
            "shard_tokens": shard_tokens,
            "input_offset": input_offset,
            "documents": documents,
            "total_tokens": total_tokens,
            "shard_index": shard_index,
            "shard_count": shard_count,
            "shard_bytes": shard_bytes,
        },
    )

    metadata = {
        "input": str(input_path),
        "documents": documents,
        "tokens": total_tokens,
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "eos_token_id": eos_id,
        "tokenizer_sha256": tokenizer_hash,
        "shard_tokens": shard_tokens,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("artifacts/tokenizer/tokenizer.json"),
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/processed/train.jsonl"),
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=Path("data/processed/validation.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/tokenized"),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--shard-tokens", type=int, default=50_000_000)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    vocab_size = tokenizer.get_vocab_size()

    if vocab_size != 16384:
        raise ValueError(
            f"Expected 16384 vocabulary entries, got {vocab_size}. "
            "Train and verify the final tokenizer first."
        )

    tokenizer_hash = fingerprint(args.tokenizer)

    encode_split(
        args.train,
        args.output / "train",
        tokenizer,
        tokenizer_hash,
        batch_size=args.batch_size,
        shard_tokens=args.shard_tokens,
    )

    encode_split(
        args.validation,
        args.output / "validation",
        tokenizer,
        tokenizer_hash,
        batch_size=args.batch_size,
        shard_tokens=args.shard_tokens,
    )


if __name__ == "__main__":
    main()
