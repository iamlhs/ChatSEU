"""HTTP and SSE contract tests for the ChatSEU demo server."""

from __future__ import annotations

from fastapi.testclient import TestClient

from chatseu.demo.engine import DemoConfig, DemoEngine
from chatseu.demo.server import create_app


def _client() -> TestClient:
    engine = DemoEngine(DemoConfig(force_local=True, stream_delay=0))
    return TestClient(create_app(engine=engine))


def test_status_describes_local_mode_sources_and_tools() -> None:
    payload = _client().get("/api/status").json()

    assert payload["mode"] == "local"
    assert payload["knowledge_chunks"] == 23
    assert len(payload["sources"]) == 5
    assert {tool["name"] for tool in payload["tools"]} == {
        "query_calendar",
        "query_schedule",
        "query_grades",
        "query_empty_classrooms",
    }


def test_stream_emits_ordered_sse_events_for_rag_answer() -> None:
    response = _client().post("/api/chat/stream", json={"message": "图书馆几点关门？"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    event_types = [line[7:] for line in response.text.splitlines() if line.startswith("event: ")]
    assert event_types[0] == "meta"
    assert event_types[-1] == "done"
    assert "citation" in event_types
    assert "token" in event_types


def test_chat_endpoint_returns_tool_trace_for_tool_question() -> None:
    response = _client().post("/api/chat", json={"message": "我想看第 1 周的课表"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["route"] == "tool"
    assert payload["tool_trace"][0]["name"] == "query_schedule"
    assert "人工智能导论" in payload["answer"]


def test_blank_message_is_rejected() -> None:
    response = _client().post("/api/chat/stream", json={"message": "   "})

    assert response.status_code == 422


def test_index_and_static_assets_are_served() -> None:
    client = _client()

    index = client.get("/")
    assert index.status_code == 200
    assert "ChatSEU" in index.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200
