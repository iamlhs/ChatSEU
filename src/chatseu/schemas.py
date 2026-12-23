"""Strict, serializable domain schemas for alignment datasets."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base model that rejects undeclared dataset fields."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ChatMessage(StrictModel):
    """One observable chat turn used as an SFT training target."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(min_length=1)


class ToolCall(StrictModel):
    """A validated request to invoke a campus tool."""

    name: str = Field(min_length=1)
    arguments: dict[str, Any]


class Evidence(StrictModel):
    """A retrieval result with stable, verifiable citation metadata."""

    doc_id: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    retrieved_at: date
    text: str = Field(min_length=1)


class SFTExample(StrictModel):
    """A supervised chat example with observable tools and evidence only."""

    id: str = Field(min_length=1)
    template_family: str = Field(min_length=1)
    messages: list[ChatMessage]
    tool_calls: list[ToolCall] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_user_and_assistant_messages(self) -> SFTExample:
        """Ensure each example has both an input and a trainable target turn."""

        roles = {message.role for message in self.messages}
        missing = {"user", "assistant"}.difference(roles)
        if missing:
            raise ValueError(
                "messages must contain at least one " + " and one ".join(sorted(missing))
            )
        return self


class PreferenceExample(StrictModel):
    """A DPO-ready pair with an auditable label origin."""

    id: str = Field(min_length=1)
    template_family: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    prompt_messages: list[ChatMessage] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    chosen: str = Field(min_length=1)
    rejected: str = Field(min_length=1)
    label_source: Literal["human", "rule"]

    @model_validator(mode="after")
    def require_distinct_responses(self) -> PreferenceExample:
        """Prevent degenerate preference pairs from entering DPO training."""

        if self.chosen == self.rejected:
            raise ValueError("chosen and rejected responses must be distinct")
        return self


class EvalCase(StrictModel):
    """A frozen evaluation contract for routing, tools, facts, and refusal."""

    id: str = Field(min_length=1)
    template_family: str = Field(min_length=1)
    query: str = Field(min_length=1)
    expected_route: str = Field(min_length=1)
    expected_tool: str | None = None
    expected_arguments: dict[str, Any] = Field(default_factory=dict)
    expected_fact_slots: dict[str, str] = Field(default_factory=dict)
    should_refuse: bool
