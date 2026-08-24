"""Behavioral and anti-hacking tests for verifiable GRPO rewards."""

from __future__ import annotations

from chatseu.training.rewards import (
    argument_reward,
    combined_reward,
    json_reward,
    tool_name_reward,
)


def test_combined_reward_prefers_exact_tool_call() -> None:
    """Accepting trailing JSON would reward repetition-based score hacking."""

    expected = {"name": "query_schedule", "arguments": {"date": "2026-09-01"}}
    exact = (
        '{"type":"tool_call","name":"query_schedule",'
        '"arguments":{"date":"2026-09-01"}}'
    )
    hacked = exact + exact

    assert combined_reward(exact, expected) > combined_reward(hacked, expected)


def test_unknown_tool_receives_negative_reward() -> None:
    """Schema-valid JSON alone must not reward a dangerous invented tool."""

    output = '{"type":"tool_call","name":"delete_student","arguments":{}}'

    assert combined_reward(
        output, {"name": "query_schedule", "arguments": {}}
    ) < 0


def test_reward_components_are_bounded_and_penalize_extra_arguments() -> None:
    """Unbounded components or extra-field tolerance invite reward hacking."""

    exact = '{"type":"tool_call","name":"query_calendar","arguments":{"date":"2026-09-01"}}'
    extra = (
        '{"type":"tool_call","name":"query_calendar",'
        '"arguments":{"date":"2026-09-01","student_id":"invented"}}'
    )
    expected = {"name": "query_calendar", "arguments": {"date": "2026-09-01"}}

    assert json_reward(exact) == 1.0
    assert tool_name_reward(exact, expected) == 1.0
    assert argument_reward(exact, expected) == 1.0
    assert 0.0 < argument_reward(extra, expected) < 1.0
    for value in (
        json_reward("not json"),
        tool_name_reward(extra, expected),
        argument_reward(extra, expected),
        combined_reward(extra, expected),
    ):
        assert -1.0 <= value <= 1.0


def test_invented_tool_result_is_rejected() -> None:
    """The model must request tools, never claim fabricated execution data."""

    invented = (
        '{"type":"tool_call","name":"query_calendar","arguments":{},'
        '"result":{"event":"invented"}}'
    )

    assert json_reward(invented) == -1.0
