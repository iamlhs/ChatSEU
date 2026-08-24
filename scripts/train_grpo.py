"""CLI for the small verifiable-reward GRPO experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chatseu.training.grpo import load_grpo_config, run_grpo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-adapter", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--dataset-limit", type=int)
    args = parser.parse_args()
    metrics = run_grpo(
        load_grpo_config(args.config),
        source_adapter=args.source_adapter,
        dataset_path=args.dataset,
        output_dir=args.output,
        max_steps=args.max_steps,
        dataset_limit=args.dataset_limit,
    )
    print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
