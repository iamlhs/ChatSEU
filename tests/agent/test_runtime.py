"""Behavioral tests for the bounded ChatSEU agent loop."""

from __future__ import annotations

from datetime import date

import pytest

from chatseu.agent.parser import ToolAction, parse_action
from chatseu.agent.runtime import ChatSEUAgent, build_system_message
from chatseu.retrieval.documents import DocumentChunk
from chatseu.retrieval.index import LocalRetriever
from chatseu.tools.registry import build_default_registry


class SequenceModel:
    """Return a fixed sequence while recording complete gateway inputs."""

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = iter(outputs)
        self.calls: list[tuple[list[dict[str, str]], list[dict]]] = []

    def generate(self, messages: list[dict[str, str]], tools: list[dict]) -> str:
        self.calls.append((messages, tools))
        return next(self.outputs)


def make_retriever() -> LocalRetriever:
    return LocalRetriever(
        [
            DocumentChunk(
                doc_id="calendar:0",
                source_url="https://example.edu/calendar",
                retrieved_at=date(2026, 8, 23),
                text="The registration date is 2026-09-01.",
            )
        ]
    )


def test_route_v2_system_prompt_makes_tool_and_citation_boundary_explicit() -> None:
    evidence = make_retriever().search("registration", k=1)

    prompt = build_system_message(evidence, version="route_v2")

    assert "term alone is sufficient for query_grades" in prompt
    assert "do not cite retrieved evidence" in prompt
    assert "calendar:0" in prompt


def test_unknown_system_prompt_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported system prompt version"):
        build_system_message([], version="future")  # type: ignore[arg-type]


def test_parser_accepts_only_exact_tool_call_schema() -> None:
    """Ignoring extra keys would admit an action outside the tool contract."""

    action = parse_action(
        '{"type":"tool_call","name":"query_calendar",'
        '"arguments":{"date":"2026-09-01"}}'
    )

    assert action == ToolAction(
        name="query_calendar", arguments={"date": "2026-09-01"}
    )


def test_agent_executes_one_tool_then_answers() -> None:
    """Skipping the execution loop would return raw tool JSON to the caller."""

    model = SequenceModel(
        [
            (
                '{"type":"tool_call","name":"query_calendar",'
                '"arguments":{"date":"2026-09-01"}}'
            ),
            "Registration is on 2026-09-01.",
        ]
    )

    response = ChatSEUAgent(
        model, build_default_registry(), make_retriever()
    ).run("What happens on September 1?")

    assert response.answer == "Registration is on 2026-09-01."
    assert response.status == "ok"
    assert response.tool_trace[0].name == "query_calendar"
    assert response.tool_trace[0].result.ok is True
    assert response.citations[0].doc_id == "calendar:0"
    assert model.calls[0][1][0]["function"]["name"] == "query_calendar"


def test_agent_repairs_invalid_json_once_then_degrades() -> None:
    """An unbounded repair loop would keep calling a malformed model forever."""

    model = SequenceModel(["{bad json", '{"type":"tool_call","name":4}'])

    response = ChatSEUAgent(
        model, build_default_registry(), make_retriever()
    ).run("Show my schedule")

    assert response.status == "degraded"
    assert response.tool_trace == []
    assert len(model.calls) == 2
    assert "valid JSON" in model.calls[1][0][-1]["content"]


def test_unknown_tool_returns_grounded_degraded_response() -> None:
    """Passing an unknown tool error back to generation could invent results."""

    model = SequenceModel(
        ['{"type":"tool_call","name":"delete_student","arguments":{}}']
    )

    response = ChatSEUAgent(
        model, build_default_registry(), make_retriever()
    ).run("Delete a student")

    assert response.status == "degraded"
    assert response.tool_trace[0].result.error_code == "UNKNOWN_TOOL"
    assert "could not be completed" in response.answer
    assert len(model.calls) == 1


def test_agent_stops_after_two_tool_calls() -> None:
    """Removing the cap would allow a model to loop over tools indefinitely."""

    call = (
        '{"type":"tool_call","name":"query_calendar",'
        '"arguments":{"date":"2026-09-01"}}'
    )
    model = SequenceModel([call, call, call])

    response = ChatSEUAgent(
        model, build_default_registry(), make_retriever(), max_tool_calls=2
    ).run("Keep checking")

    assert response.status == "degraded"
    assert len(response.tool_trace) == 2
    assert len(model.calls) == 3
    assert "tool-call limit" in response.answer
