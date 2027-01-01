"""Memory-efficient dataset for Luna uint16 token shards."""

import bisect
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenShardDataset(Dataset):
    """Read fixed-length next-token examples from binary token shards."""

    def __init__(
        self,
        directory: str | Path,
        sequence_length: int = 1024,
    ) -> None:
        self.directory = Path(directory)
        self.sequence_length = sequence_length

        metadata_path = self.directory / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)

        with metadata_path.open("r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        if not self.metadata.get("complete", False):
            raise ValueError(f"Incomplete tokenized dataset: {directory}")

        if self.metadata.get("dtype") != "uint16":
            raise ValueError("Expected uint16 token shards.")

        self.shards = sorted(self.directory.glob("shard_*.bin"))
        if not self.shards:
            raise FileNotFoundError(
                f"No shard_*.bin files found in {directory}"
            )

        self.shard_token_counts: list[int] = []
        self.cumulative_examples: list[int] = []

        total_examples = 0

        for shard in self.shards:
            size_bytes = shard.stat().st_size

            if size_bytes % 2:
                raise ValueError(f"Invalid uint16 shard size: {shard}")

            token_count = size_bytes // 2
            examples = max(
                0,
                (token_count - 1) // sequence_length,
            )

            self.shard_token_counts.append(token_count)
            total_examples += examples
            self.cumulative_examples.append(total_examples)

        if total_examples == 0:
            raise ValueError("No complete training sequences found.")

        self._maps: dict[int, np.memmap] = {}

    def __len__(self) -> int:
        return self.cumulative_examples[-1]

    def _get_map(self, shard_index: int) -> np.memmap:
        if shard_index not in self._maps:
            self._maps[shard_index] = np.memmap(
                self.shards[shard_index],
                dtype=np.uint16,
                mode="r",
            )
        return self._maps[shard_index]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0:
            index += len(self)

        if index < 0 or index >= len(self):
            raise IndexError(index)

        shard_index = bisect.bisect_right(
            self.cumulative_examples,
            index,
        )

        previous_examples = (
            self.cumulative_examples[shard_index - 1]
            if shard_index > 0
            else 0
        )

        local_index = index - previous_examples
        start = local_index * self.sequence_length

        tokens = self._get_map(shard_index)

        input_array = np.array(
            tokens[start : start + self.sequence_length],
            dtype=np.int64,
            copy=True,
        )

        target_array = np.array(
            tokens[start + 1 : start + self.sequence_length + 1],
            dtype=np.int64,
            copy=True,
        )

        return (
            torch.from_numpy(input_array),
            torch.from_numpy(target_array),
        )

    def close(self) -> None:
        for mapped in self._maps.values():
            mmap = getattr(mapped, "_mmap", None)
            if mmap is not None:
                mmap.close()

        self._maps.clear()