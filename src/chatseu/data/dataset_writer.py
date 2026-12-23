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
from chatseu.data.build_preferences import build_preference_prompts
from chatseu.data.build_sft import build_sft_dataset
from chatseu.schemas import EvalCase, SFTExample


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


def _quality_summary(
    sft_examples: list[SFTExample],
    eval_cases: list[EvalCase],
    preference_cases: list[EvalCase],
) -> dict[str, Any]:
    user_queries = [
        message.content
        for example in sft_examples
        for message in example.messages
        if message.role == "user"
    ]
    synthetic_results = 0
    for example in sft_examples:
        for message in example.messages:
            if message.role != "tool":
                continue
            payload = json.loads(message.content)
            synthetic_results += payload.get("provenance") == "synthetic_mock"
    return {
        "sft_unique_user_queries": len(set(user_queries)),
        "sft_duplicate_query_rate": (
            1 - len(set(user_queries)) / len(user_queries) if user_queries else 0.0
        ),
        "eval_unique_queries": len({case.query for case in eval_cases}),
        "preference_unique_queries": len(
            {case.query for case in preference_cases}
        ),
        "official_evidence_records": sum(
            len(example.evidence) for example in sft_examples
        ),
        "synthetic_tool_results": synthetic_results,
    }


def write_datasets(
    output: Path,
    *,
    size: int,
    seed: int,
    eval_size: int = 15,
    preference_size: int = 0,
    force: bool = False,
) -> dict[str, Any]:
    """Build all files and refuse accidental frozen-test replacement."""

    output = Path(output)
    if (output / "test.jsonl").exists() and not force:
        raise FileExistsError("refusing to overwrite frozen test set without --force")
    splits = build_sft_dataset(seed=seed, size=size)
    eval_cases = build_eval_dataset(seed=seed, size=eval_size)
    preference_cases = (
        build_preference_prompts(seed=seed + 272, size=preference_size)
        if preference_size
        else []
    )
    rows = {
        "train": splits.train,
        "validation": splits.validation,
        "test": splits.test,
        "eval": eval_cases,
    }
    if preference_cases:
        rows["preference_prompts"] = preference_cases
    encoded = {name: _jsonl(items) for name, items in rows.items()}
    hashes = {
        name: hashlib.sha256(content).hexdigest() for name, content in encoded.items()
    }
    manifest: dict[str, Any] = {
        "seed": seed,
        "requested_sft_size": size,
        "requested_eval_size": eval_size,
        "requested_preference_size": preference_size,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "counts": {name: len(items) for name, items in rows.items()},
        "family_distribution": {
            name: dict(sorted(Counter(item.template_family for item in items).items()))
            for name, items in rows.items()
        },
        "sha256": hashes,
        "quality": _quality_summary(
            splits.train + splits.validation + splits.test,
            eval_cases,
            preference_cases,
        ),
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
