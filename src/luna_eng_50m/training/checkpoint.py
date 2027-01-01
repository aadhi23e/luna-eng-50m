"""Atomic training checkpoint management."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if torch.cuda.is_available() and "cuda" in state:
        saved = state["cuda"]
        count = min(len(saved), torch.cuda.device_count())

        for index in range(count):
            torch.cuda.set_rng_state(saved[index], device=index)


def save_checkpoint(
    directory: str | Path,
    model,
    optimizer,
    scheduler,
    scaler,
    sampler,
    step: int,
    epoch: int,
    tokens_seen: int,
    config: dict,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    destination = directory / "latest.pt"
    temporary = directory / "latest.pt.tmp"

    state = {
        "step": step,
        "epoch": epoch,
        "tokens_seen": tokens_seen,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "sampler": sampler.state_dict(),
        "rng": rng_state(),
        "config": config,
    }

    with temporary.open("wb") as file:
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary, destination)

    numbered = directory / f"step_{step:08d}.pt"
    temporary_numbered = directory / f"step_{step:08d}.pt.tmp"

    with temporary_numbered.open("wb") as file:
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary_numbered, numbered)

    return destination


def load_checkpoint(
    path: str | Path,
    model,
    optimizer,
    scheduler,
    scaler,
    sampler,
    device: torch.device,
) -> dict:
    state = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    sampler.load_state_dict(state["sampler"])

    # Move optimizer state tensors to the training device.
    for optimizer_state in optimizer.state.values():
        for key, value in optimizer_state.items():
            if isinstance(value, torch.Tensor):
                optimizer_state[key] = value.to(device)

    restore_rng_state(state["rng"])

    return {
        "step": int(state["step"]),
        "epoch": int(state["epoch"]),
        "tokens_seen": int(state["tokens_seen"]),
    }


def prune_checkpoints(
    directory: str | Path,
    keep_last: int = 3,
) -> None:
    directory = Path(directory)

    checkpoints = sorted(
        directory.glob("step_*.pt"),
        key=lambda path: path.name,
    )

    for old_checkpoint in checkpoints[:-keep_last]:
        old_checkpoint.unlink(missing_ok=True)