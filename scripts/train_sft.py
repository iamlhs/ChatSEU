"""CLI for Qwen3 QLoRA supervised fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chatseu.training.sft import load_sft_config, run_sft


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--dataset-limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = load_sft_config(args.config)
    metrics = run_sft(
        cfg,
        max_steps=args.max_steps,
        dataset_limit=args.dataset_limit,
        output_dir=args.output,
    )
    print(json.dumps(metrics, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
