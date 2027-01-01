
"""Memory-conscious, resumable JSONL-to-token-shard encoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from tokenizers import Tokenizer
from tqdm import tqdm


def file_fingerprint(path: Path) -> str:
    """Calculate SHA256 without loading the file into memory."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_json_save(path: Path, data: dict[str, Any]) -> None:
    """Write checkpoint atomically."""
    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary, path)


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def restore_shards(
    output_dir: Path,
    committed_sizes: list[int],
) -> None:
    """Remove uncommitted output and restore committed shard lengths."""

    for index, size in enumerate(committed_sizes):
        shard = output_dir / f"shard_{index:05d}.bin"

        if not shard.exists():
            raise FileNotFoundError(
                f"Committed shard is missing: {shard}"
            )

        with shard.open("r+b") as file:
            file.truncate(size)

    expected = len(committed_sizes)

    for shard in output_dir.glob("shard_*.bin"):
        try:
            index = int(shard.stem.split("_")[1])
        except (IndexError, ValueError):
            continue

        if index >= expected:
            shard.unlink()


def save_metadata(
    output_dir: Path,
    metadata: dict[str, Any],
) -> None:
    atomic_json_save(output_dir / "metadata.json", metadata)


def encode_split(
    input_path: Path,
    output_dir: Path,
    tokenizer: Tokenizer,
    tokenizer_hash: str,
    *,
    batch_size: int = 32,
    max_batch_chars: int = 2_000_000,
    shard_tokens: int = 50_000_000,
) -> None:
    """Encode one JSONL split into resumable uint16 binary shards."""

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    if batch_size < 1 or max_batch_chars < 1 or shard_tokens < 1:
        raise ValueError("Batch and shard settings must be positive.")

    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "checkpoint.json"
    metadata_path = output_dir / "metadata.json"

    eos_id = tokenizer.token_to_id("<|eos|>")
    if eos_id is None:
        raise ValueError("Tokenizer is missing <|eos|>.")

    vocab_size = tokenizer.get_vocab_size()

    if vocab_size != 16384:
        raise ValueError(
            f"Expected vocabulary 16384, got {vocab_size}."
        )

    input_hash = file_fingerprint(input_path)
    resolved_input = str(input_path.resolve())

    config = {
        "input_path": resolved_input,
        "input_hash": input_hash,
        "tokenizer_hash": tokenizer_hash,
        "batch_size": batch_size,
        "max_batch_chars": max_batch_chars,
        "shard_tokens": shard_tokens,
    }

    state = load_checkpoint(checkpoint_path)

    if state is None:
        existing_shards = list(output_dir.glob("shard_*.bin"))

        if existing_shards:
            raise RuntimeError(
                "Shard files exist without a checkpoint. "
                "Move them elsewhere or remove them before starting fresh."
            )

        input_offset = 0
        documents = 0
        total_tokens = 0
        shard_sizes: list[int] = []

        state = {
            **config,
            "input_offset": input_offset,
            "documents": documents,
            "total_tokens": total_tokens,
            "shard_sizes": shard_sizes,
        }

        atomic_json_save(checkpoint_path, state)

    else:
        # These settings can safely change between batches.
        # The checkpoint is committed only after a complete batch.
        fixed_settings = [
            "input_path",
            "input_hash",
            "tokenizer_hash",
            "shard_tokens",
        ]

        for key in fixed_settings:
            if state.get(key) != config.get(key):
                raise ValueError(
                    f"Checkpoint mismatch for {key}. "
                    "Use the original input, tokenizer and shard size, "
                    "or start a fresh output directory."
                )

        input_offset = int(state["input_offset"])
        documents = int(state["documents"])
        total_tokens = int(state["total_tokens"])
        shard_sizes = list(state["shard_sizes"])

        if input_offset < 0 or input_offset > input_path.stat().st_size:
            raise ValueError("Invalid checkpoint input offset.")

        restore_shards(output_dir, shard_sizes)

    process = psutil.Process(os.getpid())
    process.cpu_percent(interval=None)
    psutil.cpu_percent(interval=None)

    start_time = time.monotonic()
    last_report = start_time

    def commit_checkpoint(offset: int) -> None:
        atomic_json_save(
            checkpoint_path,
            {
                **config,
                "input_offset": offset,
                "documents": documents,
                "total_tokens": total_tokens,
                "shard_sizes": shard_sizes,
            },
        )

    def write_tokens(ids: list[int]) -> None:
        nonlocal total_tokens

        position = 0

        while position < len(ids):
            if not shard_sizes or (
                shard_sizes[-1] // 2 >= shard_tokens
            ):
                shard_sizes.append(0)

            shard_index = len(shard_sizes) - 1
            current_tokens = shard_sizes[-1] // 2
            available = shard_tokens - current_tokens

            chunk = ids[position:position + available]

            if not chunk:
                raise RuntimeError("Unable to write token shard.")

            if min(chunk) < 0 or max(chunk) >= vocab_size:
                raise ValueError("Token ID outside vocabulary range.")

            array = np.asarray(chunk, dtype=np.uint16)
            shard_path = output_dir / f"shard_{shard_index:05d}.bin"

            mode = "ab" if shard_sizes[-1] else "wb"

            with shard_path.open(mode) as file:
                array.tofile(file)
                file.flush()
                os.fsync(file.fileno())

            shard_sizes[-1] += array.nbytes
            total_tokens += len(chunk)
            position += len(chunk)

    batch: list[tuple[int, str]] = []
    batch_chars = 0

    def process_batch(items: list[tuple[int, str]]) -> None:
        nonlocal documents, batch_chars

        if not items:
            return

        texts = [text for _, text in items]

        encodings = tokenizer.encode_batch(
            texts,
            add_special_tokens=False,
        )

        for encoding in encodings:
            ids = encoding.ids + [eos_id]
            write_tokens(ids)
            documents += 1

        # All shard writes are flushed before checkpoint commit.
        commit_checkpoint(items[-1][0])
        batch_chars = 0

    total_bytes = input_path.stat().st_size

    with tqdm(
        total=total_bytes,
        initial=input_offset,
        desc=f"Encoding {input_path.name}",
        unit="B",
        unit_scale=True,
        dynamic_ncols=True,
    ) as progress:

        with input_path.open("rb") as source:
            source.seek(input_offset)

            while True:
                line = source.readline()

                if not line:
                    break

                next_offset = source.tell()

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at byte offset {next_offset}: {exc}"
                    ) from exc

                text = record.get("text")

                if not isinstance(text, str) or not text.strip():
                    continue

                # Process before adding a document that would exceed
                # the configured character budget.
                if batch and (
                    len(batch) >= batch_size
                    or batch_chars + len(text) > max_batch_chars
                ):
                    process_batch(batch)
                    batch.clear()

                batch.append((next_offset, text))
                batch_chars += len(text)

                if (
                    len(batch) >= batch_size
                    or batch_chars >= max_batch_chars
                ):
                    process_batch(batch)
                    batch.clear()

                progress.update(next_offset - progress.n)

                now = time.monotonic()

                if now - last_report >= 1.0:
                    memory_mb = process.memory_info().rss / (1024 ** 2)

                    progress.set_postfix(
                        documents=f"{documents:,}",
                        tokens=f"{total_tokens:,}",
                        cpu=f"{process.cpu_percent():.1f}%",
                        ram=f"{memory_mb:.0f}MB",
                        refresh=False,
                    )

                    last_report = now

            process_batch(batch)

            # Commit the final file position, including trailing blank lines.
            final_offset = source.tell()
            commit_checkpoint(final_offset)
            progress.update(final_offset - progress.n)

    elapsed = time.monotonic() - start_time

    metadata = {
        "input": resolved_input,
        "documents": documents,
        "tokens": total_tokens,
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "eos_token_id": eos_id,
        "tokenizer_sha256": tokenizer_hash,
        "shard_tokens": shard_tokens,
        "shard_count": len(shard_sizes),
        "shard_sizes_bytes": shard_sizes,
        "elapsed_seconds": round(elapsed, 2),
        "complete": True,
    }

    save_metadata(output_dir, metadata)

    print(f"\nCompleted: {input_path.name}")
    print(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode JSONL corpus into resumable token shards."
    )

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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-batch-chars",
        type=int,
        default=2_000_000,
    )
    parser.add_argument(
        "--shard-tokens",
        type=int,
        default=50_000_000,
    )

    args = parser.parse_args()

    for path in (args.tokenizer, args.train, args.validation):
        if not path.is_file():
            raise FileNotFoundError(path)

    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    if tokenizer.get_vocab_size() != 16384:
        raise ValueError(
            "The final tokenizer must have exactly 16,384 entries."
        )

    required_specials = [
        "<|pad|>",
        "<|bos|>",
        "<|eos|>",
        "<|unk|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|end|>",
    ]

    special_ids = [
        tokenizer.token_to_id(token)
        for token in required_specials
    ]

    if None in special_ids or len(set(special_ids)) != 8:
        raise ValueError("Special token verification failed.")

    tokenizer_hash = file_fingerprint(args.tokenizer)

    print("Luna corpus encoder")
    print(f"Vocabulary: {tokenizer.get_vocab_size():,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Maximum batch characters: {args.max_batch_chars:,}")
    print(f"Shard limit: {args.shard_tokens:,} tokens")
    print(f"Tokenizer SHA256: {tokenizer_hash}")

    common = {
        "tokenizer": tokenizer,
        "tokenizer_hash": tokenizer_hash,
        "batch_size": args.batch_size,
        "max_batch_chars": args.max_batch_chars,
        "shard_tokens": args.shard_tokens,
    }

    encode_split(
        args.train,
        args.output / "train",
        **common,
    )

    encode_split(
        args.validation,
        args.output / "validation",
        **common,
    )

    print("\nBoth dataset splits have been encoded.")


if __name__ == "__main__":
    main()
