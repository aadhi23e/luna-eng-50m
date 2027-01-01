"""CSV metrics and hardware monitoring."""

import csv
import os
from pathlib import Path

import psutil
import torch


FIELDS = [
    "step",
    "epoch",
    "train_loss",
    "val_loss",
    "learning_rate",
    "tokens_seen",
    "tokens_per_second",
    "steps_per_second",
    "grad_norm",
    "step_time_seconds",
    "cpu_percent",
    "ram_used_mb",
    "gpu_memory_allocated_mb",
    "gpu_memory_reserved_mb",
]


class MetricsLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self.file = self.path.open(
            "a",
            newline="",
            encoding="utf-8",
        )

        self.writer = csv.DictWriter(
            self.file,
            fieldnames=FIELDS,
        )

        if self.path.stat().st_size == 0:
            self.writer.writeheader()
            self.file.flush()

    def log(self, values: dict) -> None:
        row = {field: values.get(field, "") for field in FIELDS}
        self.writer.writerow(row)
        self.file.flush()
        os.fsync(self.file.fileno())

    def close(self) -> None:
        self.file.close()


def get_resource_metrics(device: torch.device) -> dict:
    memory = psutil.virtual_memory()

    result = {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_used_mb": memory.used / (1024 ** 2),
        "gpu_memory_allocated_mb": 0.0,
        "gpu_memory_reserved_mb": 0.0,
    }

    if device.type == "cuda":
        result["gpu_memory_allocated_mb"] = (
            torch.cuda.memory_allocated(device) / (1024 ** 2)
        )

        result["gpu_memory_reserved_mb"] = (
            torch.cuda.memory_reserved(device) / (1024 ** 2)
        )

    return result