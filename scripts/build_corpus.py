"""Command-line entry point for corpus construction."""

from __future__ import annotations

import argparse

from luna_eng_50m.data.build import build_corpus


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the Luna English pretraining corpus."
    )

    parser.add_argument(
        "--config",
        default="configs/dataset.yaml",
        help="Dataset configuration YAML file.",
    )

    args = parser.parse_args()

    build_corpus(args.config)


if __name__ == "__main__":
    main()