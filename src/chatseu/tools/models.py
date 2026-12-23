"""Typed public models for deterministic campus-tool execution."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from chatseu.schemas import StrictModel


class ToolResult(StrictModel):
    """A serializable tool outcome that never exposes a raw exception."""

    ok: bool
    data: Any | None = None
    error_code: str | None = None
    message: str | None = None
    provenance: Literal["synthetic_mock"] | None = None


class ToolSpec(StrictModel):
    """The validated metadata and callable implementation for one campus tool."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        arbitrary_types_allowed=True,
    )

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    argument_model: type[BaseModel]
    handler: Callable[[BaseModel], Any]
