"""CLI for adapter-aware QLoRA DPO training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chatseu.training.dpo import load_dpo_config, run_dpo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sft-adapter", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--dataset-limit", type=int)
    args = parser.parse_args()
    metrics = run_dpo(
        load_dpo_config(args.config),
        sft_adapter=args.sft_adapter,
        dataset_path=args.dataset,
        output_dir=args.output,
        max_steps=args.max_steps,
        dataset_limit=args.dataset_limit,
    )
    print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
