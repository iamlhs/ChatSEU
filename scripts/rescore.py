"""Recompute evaluation metrics from stored responses after a frozen-label fix."""

from __future__ import annotations

import argparse
from pathlib import Path

from chatseu.data.io import read_jsonl
from chatseu.evaluation.evaluator import EvaluationRecord, rescore_records
from chatseu.evaluation.report import write_report_files
from chatseu.schemas import EvalCase


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = rescore_records(
        read_jsonl(args.cases, EvalCase),
        read_jsonl(args.records, EvaluationRecord),
        checkpoint=args.checkpoint,
        seed=args.seed,
    )
    write_report_files(report, args.output)
    print(f"rescored {len(report.records)} cases into {args.output}")


if __name__ == "__main__":
    main()
