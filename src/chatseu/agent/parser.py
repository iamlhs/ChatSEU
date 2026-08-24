"""Parse model output into a direct answer or a strict tool action."""

from __future__ import annotations

import json
from json import JSONDecodeError
from typing import Any, Literal

from pydantic import Field, ValidationError

from chatseu.schemas import StrictModel


class ActionParseError(ValueError):
    """Raised when model output resembles an action but violates its schema."""


class DirectAction(StrictModel):
    """A user-facing answer that requires no tool execution."""

    type: Literal["direct"] = "direct"
    content: str = Field(min_length=1)


class ToolAction(StrictModel):
    """A model-requested tool call with untrusted arguments."""

    type: Literal["tool_call"] = "tool_call"
    name: str = Field(min_length=1)
    arguments: dict[str, Any]


AgentAction = DirectAction | ToolAction


def parse_action(text: str) -> AgentAction:
    """Treat ordinary text as an answer and strictly validate JSON actions."""

    stripped = text.strip()
    if not stripped:
        raise ActionParseError("model output is empty")
    if not stripped.startswith("{"):
        return DirectAction(content=stripped)
    try:
        payload = json.loads(stripped)
    except JSONDecodeError as exc:
        raise ActionParseError("tool action is not valid JSON") from exc
    try:
        return ToolAction.model_validate(payload)
    except ValidationError as exc:
        raise ActionParseError("tool action does not match the exact schema") from exc
