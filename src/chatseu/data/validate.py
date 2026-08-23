"""Cross-record safety checks for JSONL alignment datasets."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chatseu.config import DataConfig
from chatseu.schemas import SFTExample

from .io import read_jsonl


_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9][A-Za-z0-9_-]*", re.IGNORECASE),
    re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----", re.IGNORECASE),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b", re.IGNORECASE),
)
_PII_PATTERNS = (
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,63}\b"),
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    re.compile(r"学号\s*[:：]?\s*\d{8,12}(?!\d)"),
)


@dataclass(frozen=True)
class ValidationReport:
    """A compact audit summary returned after all checks succeed."""

    total_examples: int
    split_counts: dict[str, int]


def assert_no_family_leakage(
    first_split: Sequence[SFTExample], second_split: Sequence[SFTExample]
) -> None:
    """Reject template families shared by two otherwise independent splits."""

    overlap = {example.template_family for example in first_split}.intersection(
        example.template_family for example in second_split
    )
    if overlap:
        rendered = ", ".join(sorted(overlap))
        raise ValueError(f"template_family overlap between dataset splits: {rendered}")


def validate_dataset(
    paths: DataConfig | Mapping[str, Path] | Sequence[Path],
) -> ValidationReport:
    """Validate SFT JSONL split files and return their audited row counts.

    ``DataConfig`` is accepted directly so callers can validate the paths loaded
    from the application configuration.  Mappings are useful for explicit test
    or ad-hoc split names; sequences receive stable ``split_<index>`` names.
    """

    split_paths = _normalise_paths(paths)
    split_examples = {
        split_name: read_jsonl(path, SFTExample) for split_name, path in split_paths.items()
    }
    _assert_unique_ids(split_examples)
    _assert_no_split_leakage(split_examples)
    _assert_no_sensitive_data(split_examples)

    split_counts = {name: len(examples) for name, examples in split_examples.items()}
    return ValidationReport(total_examples=sum(split_counts.values()), split_counts=split_counts)


def _normalise_paths(
    paths: DataConfig | Mapping[str, Path] | Sequence[Path],
) -> dict[str, Path]:
    if isinstance(paths, DataConfig):
        return {"train": paths.train_path, "validation": paths.validation_path}
    if isinstance(paths, Mapping):
        return {str(name): Path(path) for name, path in paths.items()}
    return {f"split_{index}": Path(path) for index, path in enumerate(paths)}


def _assert_unique_ids(split_examples: Mapping[str, Sequence[SFTExample]]) -> None:
    seen: dict[str, str] = {}
    for split_name, examples in split_examples.items():
        for example in examples:
            previous_split = seen.get(example.id)
            if previous_split is not None:
                raise ValueError(
                    f"duplicate example id {example.id!r} in {previous_split} and {split_name}"
                )
            seen[example.id] = split_name


def _assert_no_split_leakage(split_examples: Mapping[str, Sequence[SFTExample]]) -> None:
    split_names = list(split_examples)
    for index, first_name in enumerate(split_names):
        for second_name in split_names[index + 1 :]:
            assert_no_family_leakage(split_examples[first_name], split_examples[second_name])


def _assert_no_sensitive_data(split_examples: Mapping[str, Sequence[SFTExample]]) -> None:
    for split_name, examples in split_examples.items():
        for example in examples:
            sensitive_kind = _find_sensitive_data(example.model_dump(mode="json"))
            if sensitive_kind is not None:
                raise ValueError(
                    f"possible {sensitive_kind} in {split_name} example {example.id!r}"
                )


def _find_sensitive_data(value: Any) -> str | None:
    if isinstance(value, str):
        if any(pattern.search(value) for pattern in _SECRET_PATTERNS):
            return "secret"
        if any(pattern.search(value) for pattern in _PII_PATTERNS):
            return "PII"
    if isinstance(value, Mapping):
        for key, item in value.items():
            found = _find_sensitive_data(key) or _find_sensitive_data(item)
            if found is not None:
                return found
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for item in value:
            found = _find_sensitive_data(item)
            if found is not None:
                return found
    return None
