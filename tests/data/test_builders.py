"""Behavioral tests for reproducible SFT and evaluation data builders."""

from __future__ import annotations

import hashlib
import json

import pytest

from chatseu.data.build_eval import build_eval_dataset
from chatseu.data.build_sft import build_sft_dataset
from chatseu.data.dataset_writer import write_datasets
from chatseu.tools.models import ToolResult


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


def test_eval_library_hours_match_space_specific_official_source() -> None:
    cases = build_eval_dataset(seed=42, size=100)
    expected_by_space = {
        "B107 自修室": "23:00",
        "B502 特藏阅览室": "17:00",
        "饭牛草堂": "17:00",
    }

    for case in cases:
        if case.expected_route != "rag":
            continue
        for space, closing_time in expected_by_space.items():
            if space in case.query:
                assert case.expected_fact_slots["closing_time"] == closing_time


def test_portfolio_sft_dataset_is_diverse_balanced_and_source_grounded() -> None:
    """Scaling slot replacement alone would create hundreds of duplicate rows."""

    splits = build_sft_dataset(seed=42, size=240)
    examples = splits.train + splits.validation + splits.test
    user_queries = {
        message.content
        for example in examples
        for message in example.messages
        if message.role == "user"
    }
    route_counts: dict[str, int] = {}
    for example in examples:
        route = example.template_family.split("_", maxsplit=1)[0]
        route_counts[route] = route_counts.get(route, 0) + 1
        for evidence in example.evidence:
            assert evidence.source_url.startswith(
                ("https://jwc.seu.edu.cn/", "https://lib.seu.edu.cn/", "https://wx.seu.edu.cn/")
            )
        for message in example.messages:
            if message.role == "tool":
                assert json.loads(message.content)["provenance"] == "synthetic_mock"

    assert len(user_queries) >= 180
    assert route_counts == {
        "clarify": 48,
        "rag": 48,
        "refuse": 48,
        "tool": 48,
        "rag-tool": 48,
    }


def test_wuxi_classroom_evidence_is_only_used_for_wuxi_tool_calls() -> None:
    """A Wuxi notice cannot support classroom claims about another campus."""

    splits = build_sft_dataset(seed=42, size=240)
    examples = splits.train + splits.validation + splits.test

    for example in examples:
        if not any(item.doc_id.startswith("wuxi-classrooms:") for item in example.evidence):
            continue
        classroom_calls = [
            call for call in example.tool_calls if call.name == "query_empty_classrooms"
        ]
        assert classroom_calls
        assert all(call.arguments["campus"] == "无锡" for call in classroom_calls)


def test_every_tool_training_trace_ends_with_a_runtime_shaped_final_answer() -> None:
    """Call-only targets teach the model to call tools again after observations."""

    splits = build_sft_dataset(seed=42, size=240)
    examples = splits.train + splits.validation + splits.test

    for example in examples:
        if not example.tool_calls:
            continue
        tool_indexes = [
            index for index, message in enumerate(example.messages) if message.role == "tool"
        ]
        assert tool_indexes, example.id
        for index in tool_indexes:
            result = ToolResult.model_validate_json(example.messages[index].content)
            assert result.ok is True
            assert result.provenance == "synthetic_mock"
        final = example.messages[tool_indexes[-1] + 1]
        assert final.role == "assistant"
        assert '"type":"tool_call"' not in final.content


def test_large_eval_and_preference_prompts_are_distinct_and_balanced() -> None:
    from chatseu.data.build_preferences import build_preference_prompts

    eval_cases = build_eval_dataset(seed=42, size=100)
    preference_cases = build_preference_prompts(seed=314, size=80)

    assert len({case.query for case in eval_cases}) >= 90
    assert len({case.query for case in preference_cases}) >= 72
    assert {case.query for case in eval_cases}.isdisjoint(
        case.query for case in preference_cases
    )
    assert all("_preference_" in case.template_family for case in preference_cases)
    assert {
        route: sum(case.expected_route == route for case in eval_cases)
        for route in ("rag", "tool", "rag_tool", "clarify", "refuse")
    } == {route: 20 for route in ("rag", "tool", "rag_tool", "clarify", "refuse")}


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


def test_writer_exports_portfolio_eval_and_preference_collections(tmp_path) -> None:
    output = tmp_path / "portfolio"

    manifest = write_datasets(
        output,
        size=240,
        eval_size=100,
        preference_size=80,
        seed=42,
    )

    assert manifest["counts"] == {
        "train": 168,
        "validation": 36,
        "test": 36,
        "eval": 100,
        "preference_prompts": 80,
    }
    assert len(manifest["sha256"]) == 5
    assert (output / "preference_prompts.jsonl").read_text(encoding="utf-8").count("\n") == 80
    assert manifest["quality"]["sft_unique_user_queries"] >= 180
    assert manifest["quality"]["eval_unique_queries"] >= 90
    assert manifest["quality"]["preference_unique_queries"] >= 72
    assert manifest["quality"]["official_evidence_records"] > 0
    assert manifest["quality"]["synthetic_tool_results"] > 0
