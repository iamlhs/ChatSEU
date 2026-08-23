"""JSONL input helpers for strict dataset models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel


ModelT = TypeVar("ModelT", bound=BaseModel)


def read_jsonl(path: Path, model_type: type[ModelT]) -> list[ModelT]:
    """Read non-empty JSONL rows and validate every row with ``model_type``."""

    examples: list[ModelT] = []
    with path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                examples.append(model_type.model_validate(payload))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid dataset row: {exc}") from exc
    return examples
