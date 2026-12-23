"""Behavioral tests for the deterministic synthetic campus-tool registry."""

from __future__ import annotations

from pydantic import BaseModel

from chatseu.tools.models import ToolSpec
from chatseu.tools.registry import ToolRegistry, build_default_registry


def test_empty_classroom_query_is_deterministic() -> None:
    """Changing the fixture lookup would return a different available room."""

    result = build_default_registry().execute(
        "query_empty_classrooms",
        {"campus": "\u4e5d\u9f99\u6e56", "date": "2026-09-01", "period": [3, 4]},
    )

    assert result.ok is True
    assert result.provenance == "synthetic_mock"
    assert result.data[0]["room"] == "\u6559\u4e00-101"


def test_empty_classroom_results_do_not_mutate_source_fixtures() -> None:
    """A shallow fixture copy would let one caller corrupt a later result."""

    registry = build_default_registry()
    arguments = {
        "campus": "\u4e5d\u9f99\u6e56",
        "date": "2026-09-01",
        "period": [3, 4],
    }
    first_result = registry.execute("query_empty_classrooms", arguments)
    first_result.data[0]["period"].clear()

    repeated_result = registry.execute("query_empty_classrooms", arguments)

    assert repeated_result.data[0]["period"] == [3, 4]


def test_mock_tools_cover_generated_portfolio_slots() -> None:
    registry = build_default_registry()

    schedule = registry.execute("query_schedule", {"week": 17})
    grades = registry.execute("query_grades", {"term": "2027-spring"})
    classroom = registry.execute(
        "query_empty_classrooms",
        {"campus": "无锡", "date": "2026-10-22", "period": [2, 3]},
    )

    assert schedule.ok and schedule.data[0]["week"] == 17
    assert grades.ok and grades.data[0]["term"] == "2027-spring"
    assert classroom.ok and classroom.data == [
        {
            "campus": "无锡",
            "date": "2026-10-22",
            "period": [2, 3],
            "room": "博雅楼A-201",
        }
    ]


def test_invalid_tool_arguments_are_a_safe_validation_error() -> None:
    """Skipping argument validation would expose malformed requests to a tool."""

    result = build_default_registry().execute(
        "query_empty_classrooms",
        {"campus": "\u4e5d\u9f99\u6e56", "date": "not-a-date", "period": [3, 4]},
    )

    assert result.ok is False
    assert result.error_code == "VALIDATION_ERROR"
    assert result.message


def test_unknown_tool_is_safe_error() -> None:
    """Removing the unknown-name guard would let unsupported calls raise."""

    result = build_default_registry().execute("delete_student", {})

    assert result.ok is False
    assert result.error_code == "UNKNOWN_TOOL"


def test_handler_exception_is_a_safe_execution_error() -> None:
    """Letting tool handler exceptions escape would break the agent loop."""

    class Arguments(BaseModel):
        pass

    def fail(_: Arguments) -> list[dict[str, str]]:
        raise RuntimeError("fixture unavailable")

    registry = ToolRegistry(
        [
            ToolSpec(
                name="broken",
                description="Test-only failing tool.",
                argument_model=Arguments,
                handler=fail,
            )
        ]
    )

    result = registry.execute("broken", {})

    assert result.ok is False
    assert result.error_code == "EXECUTION_ERROR"
    assert result.message == "Tool execution failed."
