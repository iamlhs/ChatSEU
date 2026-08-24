"""Dependency-light tests for GRPO dataset and reward adapters."""

from __future__ import annotations

import pytest

from chatseu.schemas import PreferenceExample
from chatseu.training.grpo import (
    format_grpo_example,
    json_component_reward,
    tool_component_reward,
)


def _preference(chosen: str) -> PreferenceExample:
    return PreferenceExample(
        id="grpo-1",
        template_family="schedule",
        prompt="查询 2026-09-01 的课表",
        chosen=chosen,
        rejected="无法查询。",
        label_source="rule",
    )


def test_format_grpo_example_keeps_only_prompt_and_expected_action() -> None:
    row = format_grpo_example(
        _preference(
            '{"type":"tool_call","name":"query_schedule",'
            '"arguments":{"date":"2026-09-01"}}'
        )
    )

    assert set(row) == {"prompt", "expected"}
    assert row["prompt"][-1] == {
        "role": "user",
        "content": "查询 2026-09-01 的课表",
    }
    assert row["expected"] == {
        "name": "query_schedule",
        "arguments": {"date": "2026-09-01"},
    }


def test_format_grpo_example_rejects_non_verifiable_target() -> None:
    with pytest.raises(ValueError, match="verifiable tool call"):
        format_grpo_example(_preference("明天有两节课。"))


def test_component_rewards_accept_trl_conversational_completions() -> None:
    completions = [
        [
            {
                "role": "assistant",
                "content": (
                    '{"type":"tool_call","name":"query_schedule",'
                    '"arguments":{"date":"2026-09-01"}}'
                ),
            }
        ],
        [{"role": "assistant", "content": "not json"}],
    ]
    expected = [
        {"name": "query_schedule", "arguments": {"date": "2026-09-01"}},
        {"name": "query_schedule", "arguments": {"date": "2026-09-01"}},
    ]

    assert json_component_reward(completions, expected=expected) == [1.0, -1.0]
    assert tool_component_reward(completions, expected=expected) == [1.0, -1.0]
