"""Append deterministic routing hard negatives to existing SFT splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from chatseu.data.build_hard_negatives import build_routing_hard_negatives
from chatseu.data.io import read_jsonl
from chatseu.schemas import SFTExample


def _encode(rows: list[SFTExample]) -> bytes:
    return "".join(
        json.dumps(row.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
        + "\n"
        for row in rows
    ).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-train", type=Path, required=True)
    parser.add_argument("--base-validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-pairs", type=int, default=24)
    parser.add_argument("--validation-pairs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    train = read_jsonl(args.base_train, SFTExample)
    validation = read_jsonl(args.base_validation, SFTExample)
    train.extend(build_routing_hard_negatives(args.seed, args.train_pairs))
    validation.extend(
        build_routing_hard_negatives(args.seed + 1000, args.validation_pairs)
    )
    encoded = {"train": _encode(train), "validation": _encode(validation)}
    args.output.mkdir(parents=True)
    for split, content in encoded.items():
        (args.output / f"{split}.jsonl").write_bytes(content)
    manifest = {
        "seed": args.seed,
        "base_train": str(args.base_train),
        "base_validation": str(args.base_validation),
        "hard_negative_train_pairs": args.train_pairs,
        "hard_negative_validation_pairs": args.validation_pairs,
        "counts": {"train": len(train), "validation": len(validation)},
        "sha256": {
            split: hashlib.sha256(content).hexdigest()
            for split, content in encoded.items()
        },
    }
    (args.output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
