"""Command-line entry point for reproducible ChatSEU datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

from chatseu.data.dataset_writer import write_datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--eval-size", type=int, default=15)
    parser.add_argument("--preference-size", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = write_datasets(
        args.output,
        size=args.size,
        seed=args.seed,
        eval_size=args.eval_size,
        preference_size=args.preference_size,
        force=args.force,
    )
    print(
        f"wrote {sum(manifest['counts'].values())} rows to {args.output} "
        f"with seed {args.seed}"
    )


if __name__ == "__main__":
    main()
