"""Checkpointable random batch sampler."""

import torch


class ResumableBatchSampler:
    """Generate shuffled batches and preserve the exact next batch."""

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        seed: int = 42,
    ) -> None:
        self.dataset_size = dataset_size
        self.batch_size = batch_size

        self.generator = torch.Generator()
        self.generator.manual_seed(seed)

        self.permutation = torch.randperm(
            dataset_size,
            generator=self.generator,
        )

        self.position = 0

    def __iter__(self):
        while self.position < self.dataset_size:
            end = min(
                self.position + self.batch_size,
                self.dataset_size,
            )

            batch = self.permutation[self.position:end].tolist()

            # Advance before yielding so checkpoint state identifies
            # the next batch after this one.
            self.position = end

            yield batch

    def __len__(self) -> int:
        remaining = self.dataset_size - self.position
        return (remaining + self.batch_size - 1) // self.batch_size

    def reset(self) -> None:
        self.permutation = torch.randperm(
            self.dataset_size,
            generator=self.generator,
        )
        self.position = 0

    def state_dict(self) -> dict:
        return {
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "permutation": self.permutation,
            "position": self.position,
            "generator_state": self.generator.get_state(),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["dataset_size"] != self.dataset_size:
            raise ValueError("Dataset size differs from checkpoint.")

        if state["batch_size"] != self.batch_size:
            raise ValueError("Batch size differs from checkpoint.")

        self.permutation = state["permutation"].clone()
        self.position = int(state["position"])
        self.generator.set_state(state["generator_state"])

        if not 0 <= self.position <= self.dataset_size:
            raise ValueError("Invalid sampler position.")