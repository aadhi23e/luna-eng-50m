"""Launch Luna English 50M pretraining."""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from luna_eng_50m.training.trainer import train


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    required = [
        "training",
        "optimizer",
        "scheduler",
        "data",
        "checkpoint",
        "evaluation",
    ]

    for key in required:
        if key not in config:
            raise ValueError(f"Missing configuration section: {key}")

    return config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Luna English 50M."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/pretraining.yaml"),
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoints/pretraining/latest.pt.",
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Stop after this many optimizer updates.",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    seed = config["training"]["seed"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train(
        config,
        resume=args.resume,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()