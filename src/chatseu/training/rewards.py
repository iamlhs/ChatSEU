"""Bounded, verifiable reward components for structured campus actions."""

from __future__ import annotations

import json
from json import JSONDecodeError
from typing import Any


KNOWN_TOOLS = {
    "query_calendar",
    "query_schedule",
    "query_grades",
    "query_empty_classrooms",
}


def _tool_action(completion: str) -> dict[str, Any] | None:
    """Parse exactly one complete tool-call object with no invented fields."""

    decoder = json.JSONDecoder()
    try:
        payload, end = decoder.raw_decode(completion.strip())
    except (JSONDecodeError, TypeError):
        return None
    if completion.strip()[end:].strip():
        return None
    if not isinstance(payload, dict) or set(payload) != {"type", "name", "arguments"}:
        return None
    if payload.get("type") != "tool_call":
        return None
    if not isinstance(payload.get("name"), str) or not payload["name"]:
        return None
    if not isinstance(payload.get("arguments"), dict):
        return None
    return payload


def json_reward(completion: str, *_: Any, **__: Any) -> float:
    """Reward an exact single action object and reject all malformed variants."""

    return 1.0 if _tool_action(completion) is not None else -1.0


def tool_name_reward(
    completion: str, expected: dict[str, Any], *_: Any, **__: Any
) -> float:
    """Reward the expected registered tool and penalize unknown names."""

    action = _tool_action(completion)
    if action is None or action["name"] not in KNOWN_TOOLS:
        return -1.0
    return 1.0 if action["name"] == expected.get("name") else 0.0


def argument_reward(
    completion: str, expected: dict[str, Any], *_: Any, **__: Any
) -> float:
    """Return field-level F1 so missing and extra arguments both reduce reward."""

    action = _tool_action(completion)
    if action is None:
        return -1.0
    actual_arguments = action["arguments"]
    expected_arguments = expected.get("arguments", {})
    if not isinstance(expected_arguments, dict):
        return -1.0
    true_positive = sum(
        key in expected_arguments and expected_arguments[key] == value
        for key, value in actual_arguments.items()
    )
    precision = (
        true_positive / len(actual_arguments)
        if actual_arguments
        else float(not expected_arguments)
    )
    recall = (
        true_positive / len(expected_arguments)
        if expected_arguments
        else float(not actual_arguments)
    )
    return (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )


def answer_reward(
    completion: str, expected: dict[str, Any], *_: Any, **__: Any
) -> float:
    """Reward explicit expected fact strings for non-tool auxiliary tasks."""

    facts = expected.get("facts", [])
    if not facts:
        return 0.0
    if not isinstance(facts, list):
        return -1.0
    return sum(str(fact) in completion for fact in facts) / len(facts)


def combined_reward(
    completion: str, expected: dict[str, Any], *_: Any, **__: Any
) -> float:
    """Combine bounded components with tool validity as the dominant signal."""

    if _tool_action(completion) is None:
        return -1.0
    score = (
        0.2 * json_reward(completion)
        + 0.6 * tool_name_reward(completion, expected)
        + 0.2 * argument_reward(completion, expected)
    )
    return max(-1.0, min(1.0, score))
