"""Atomic JSONL output and provenance manifest for generated datasets."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from chatseu.data.build_eval import build_eval_dataset
from chatseu.data.build_sft import build_sft_dataset


def _jsonl(rows: list[BaseModel]) -> bytes:
    content = "".join(
        json.dumps(row.model_dump(mode="json"), ensure_ascii=False, sort_keys=True) + "\n"
        for row in rows
    )
    return content.encode("utf-8")


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_datasets(
    output: Path, *, size: int, seed: int, eval_size: int = 15, force: bool = False
) -> dict[str, Any]:
    """Build all files and refuse accidental frozen-test replacement."""

    output = Path(output)
    if (output / "test.jsonl").exists() and not force:
        raise FileExistsError("refusing to overwrite frozen test set without --force")
    splits = build_sft_dataset(seed=seed, size=size)
    rows = {
        "train": splits.train,
        "validation": splits.validation,
        "test": splits.test,
        "eval": build_eval_dataset(seed=seed, size=eval_size),
    }
    encoded = {name: _jsonl(items) for name, items in rows.items()}
    hashes = {
        name: hashlib.sha256(content).hexdigest() for name, content in encoded.items()
    }
    manifest: dict[str, Any] = {
        "seed": seed,
        "requested_sft_size": size,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "counts": {name: len(items) for name, items in rows.items()},
        "family_distribution": {
            name: dict(sorted(Counter(item.template_family for item in items).items()))
            for name, items in rows.items()
        },
        "sha256": hashes,
    }
    for name, content in encoded.items():
        _atomic_write(output / f"{name}.jsonl", content)
    _atomic_write(
        output / "dataset_manifest.json",
        (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        ),
    )
    return manifest
