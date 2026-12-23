"""Safe dispatch for validated, deterministic campus tools."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydantic import ValidationError

from chatseu.schemas import ToolCall
from chatseu.tools.mock_data import (
    CalendarArguments,
    EmptyClassroomsArguments,
    GradesArguments,
    ScheduleArguments,
    query_calendar,
    query_empty_classrooms,
    query_grades,
    query_schedule,
)
from chatseu.tools.models import ToolResult, ToolSpec


class ToolRegistry:
    """Dispatch known tools while converting all agent-facing failures to results."""

    def __init__(self, specs: Iterable[ToolSpec] = ()) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ToolSpec) -> None:
        """Add a uniquely named tool specification to the registry."""

        if spec.name in self._specs:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._specs[spec.name] = spec

    def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Validate and execute a tool request without exposing raw exceptions."""

        try:
            call = ToolCall(name=name, arguments=arguments)
        except (TypeError, ValueError, ValidationError):
            return ToolResult(
                ok=False,
                error_code="VALIDATION_ERROR",
                message="Invalid tool request.",
            )
        return self.execute_call(call)

    def execute_call(self, call: ToolCall) -> ToolResult:
        """Execute an already validated ``ToolCall`` from the alignment schema."""

        spec = self._specs.get(call.name)
        if spec is None:
            return ToolResult(
                ok=False,
                error_code="UNKNOWN_TOOL",
                message="Tool is not registered.",
            )

        try:
            parsed_arguments = spec.argument_model.model_validate(call.arguments)
        except (TypeError, ValueError, ValidationError):
            return ToolResult(
                ok=False,
                error_code="VALIDATION_ERROR",
                message="Invalid tool arguments.",
            )

        try:
            data = spec.handler(parsed_arguments)
        except Exception:
            return ToolResult(
                ok=False,
                error_code="EXECUTION_ERROR",
                message="Tool execution failed.",
            )

        return ToolResult(ok=True, data=data, provenance="synthetic_mock")

    def schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function schemas in registration order."""

        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.argument_model.model_json_schema(),
                },
            }
            for spec in self._specs.values()
        ]


def build_default_registry() -> ToolRegistry:
    """Build the fixed set of synthetic campus tools used by local workflows."""

    return ToolRegistry(
        [
            ToolSpec(
                name="query_calendar",
                description="Query synthetic academic calendar events by date.",
                argument_model=CalendarArguments,
                handler=query_calendar,
            ),
            ToolSpec(
                name="query_schedule",
                description="Query a synthetic weekly class schedule.",
                argument_model=ScheduleArguments,
                handler=query_schedule,
            ),
            ToolSpec(
                name="query_grades",
                description="Query synthetic grades by academic term.",
                argument_model=GradesArguments,
                handler=query_grades,
            ),
            ToolSpec(
                name="query_empty_classrooms",
                description="Query synthetic available classrooms by campus and period.",
                argument_model=EmptyClassroomsArguments,
                handler=query_empty_classrooms,
            ),
        ]
    )
