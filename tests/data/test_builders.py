"""Behavioral tests for reproducible SFT and evaluation data builders."""

from __future__ import annotations

import hashlib
import json

import pytest

from chatseu.data.build_eval import build_eval_dataset
from chatseu.data.build_sft import build_sft_dataset
from chatseu.data.dataset_writer import write_datasets


def test_builder_is_deterministic_and_family_safe() -> None:
    """Per-row random splitting would leak paraphrases across frozen splits."""

    first = build_sft_dataset(seed=42, size=40)
    second = build_sft_dataset(seed=42, size=40)

    assert first.model_dump() == second.model_dump()
    train_families = {item.template_family for item in first.train}
    validation_families = {item.template_family for item in first.validation}
    test_families = {item.template_family for item in first.test}
    assert train_families.isdisjoint(validation_families)
    assert train_families.isdisjoint(test_families)
    assert validation_families.isdisjoint(test_families)
    assert len(first.train) + len(first.validation) + len(first.test) == 40


def test_eval_builder_has_stable_ids_and_all_behavior_routes() -> None:
    """Dropping a route would make checkpoint evaluation blind to that behavior."""

    cases = build_eval_dataset(seed=42, size=15)

    assert cases == build_eval_dataset(seed=42, size=15)
    assert len({case.id for case in cases}) == 15
    assert {case.expected_route for case in cases} == {
        "rag",
        "tool",
        "rag_tool",
        "clarify",
        "refuse",
    }


def test_writer_records_counts_and_content_hashes(tmp_path) -> None:
    """Hashing a different serialization would make run provenance unverifiable."""

    output = tmp_path / "dataset"
    manifest = write_datasets(output, size=40, seed=42)

    assert manifest["counts"] == {
        "train": 28,
        "validation": 6,
        "test": 6,
        "eval": 15,
    }
    for split in ("train", "validation", "test", "eval"):
        content = (output / f"{split}.jsonl").read_bytes()
        assert manifest["sha256"][split] == hashlib.sha256(content).hexdigest()
        assert len(content.splitlines()) == manifest["counts"][split]
    stored = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert stored["sha256"] == manifest["sha256"]


def test_writer_refuses_to_replace_frozen_test_without_force(tmp_path) -> None:
    """Silently overwriting test.jsonl would invalidate model comparisons."""

    output = tmp_path / "dataset"
    write_datasets(output, size=20, seed=42)

    with pytest.raises(FileExistsError, match="frozen test"):
        write_datasets(output, size=20, seed=7)

    replaced = write_datasets(output, size=20, seed=7, force=True)
    assert replaced["seed"] == 7
