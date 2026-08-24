"""Serving contract tests that never load a GPU model."""

from __future__ import annotations

from datetime import date

from fastapi.testclient import TestClient

from chatseu.agent.runtime import AgentResponse, ToolTrace
from chatseu.schemas import Evidence
from chatseu.serving.api import create_app
from chatseu.tools.models import ToolResult


class FakeAgent:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, query: str) -> AgentResponse:
        self.calls += 1
        return AgentResponse(
            answer=f"回答：{query}",
            status="ok",
            citations=[
                Evidence(
                    doc_id="library:0",
                    source_url="https://example.edu/library",
                    retrieved_at=date(2026, 8, 23),
                    text="图书馆工作日开放至 22:00。",
                )
            ],
            tool_trace=[
                ToolTrace(
                    name="query_calendar",
                    arguments={"date": "2026-09-01"},
                    result=ToolResult(ok=True, data=[]),
                )
            ],
        )


def test_health_does_not_call_agent() -> None:
    agent = FakeAgent()
    response = TestClient(create_app(agent=agent)).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}
    assert agent.calls == 0


def test_chat_returns_trace_and_citations() -> None:
    body = TestClient(create_app(agent=FakeAgent())).post(
        "/v1/chat", json={"message": "图书馆几点闭馆？"}
    )

    assert body.status_code == 200
    payload = body.json()
    assert payload["answer"].startswith("回答")
    assert payload["citations"][0]["doc_id"] == "library:0"
    assert payload["tool_trace"][0]["name"] == "query_calendar"


def test_stream_uses_explicit_sse_event_types() -> None:
    response = TestClient(create_app(agent=FakeAgent())).post(
        "/v1/chat/stream", json={"message": "查询校历"}
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    event_types = {
        line.removeprefix("event: ")
        for line in response.text.splitlines()
        if line.startswith("event: ")
    }
    assert event_types == {"metadata", "token", "tool", "citation", "done"}


def test_blank_message_is_rejected_before_agent_call() -> None:
    agent = FakeAgent()
    response = TestClient(create_app(agent=agent)).post(
        "/v1/chat", json={"message": "   "}
    )

    assert response.status_code == 422
    assert agent.calls == 0
