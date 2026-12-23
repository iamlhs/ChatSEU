"""HTTP and SSE contract tests for the ChatSEU demo server."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from chatseu.demo.engine import DemoConfig, DemoEngine
from chatseu.demo.infra.service import BackendService, BackendSettings
from chatseu.demo.server import create_app


def _client() -> TestClient:
    engine = DemoEngine(DemoConfig(force_local=True, stream_delay=0))
    return TestClient(create_app(engine=engine))


def _client_with_backend(**settings: object) -> tuple[TestClient, BackendService]:
    engine = DemoEngine(DemoConfig(force_local=True, stream_delay=0))
    defaults: dict[str, object] = {"state_db": ":memory:", "rate_limit_limit": 1000, "idempotency_ttl": 300.0}
    defaults.update(settings)
    backend = BackendService(BackendSettings(**defaults))  # type: ignore[arg-type]
    return TestClient(create_app(engine=engine, backend=backend)), backend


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


def test_md5_idempotency_replays_completed_request_and_rejects_conflict() -> None:
    client, _ = _client_with_backend()
    body = {"message": "查一下我 2026-fall 的成绩"}
    headers = {"X-Session-Id": "s-idem", "X-User-Id": "u-idem", "X-Request-Id": "req-idem-1"}

    first = client.post("/api/chat", json=body, headers=headers)
    assert first.status_code == 200
    assert first.headers["X-Request-Id"] == "req-idem-1"

    # Same X-Request-Id is an idempotent retry and replays the stored answer.
    replay = client.post("/api/chat", json=body, headers=headers)
    assert replay.status_code == 200
    assert replay.headers["X-Idempotent-Replay"] == "true"
    assert replay.json()["answer"] == first.json()["answer"]

    # A new request id without Idempotency-Key is treated as a new user question.
    fresh = client.post("/api/chat", json=body, headers={**headers, "X-Request-Id": "req-idem-2"})
    assert fresh.status_code == 200
    assert "X-Idempotent-Replay" not in fresh.headers

    # Same Idempotency-Key + same fingerprint across retries => replay stored result.
    idem_headers = {**headers, "X-Request-Id": "req-idem-5", "X-Idempotency-Key": "idem-md5-1"}
    first_idem = client.post("/api/chat", json=body, headers=idem_headers)
    assert first_idem.status_code == 200
    replay_idem = client.post(
        "/api/chat",
        json=body,
        headers={**idem_headers, "X-Request-Id": "req-idem-6"},
    )
    assert replay_idem.status_code == 200
    assert replay_idem.headers["X-Idempotent-Replay"] == "true"
    assert replay_idem.json()["answer"] == first_idem.json()["answer"]

    conflict = client.post(
        "/api/chat",
        json={"message": "换一个问题"},
        headers={**idem_headers, "X-Request-Id": "req-idem-7"},
    )
    assert conflict.status_code == 409
    assert "幂等键" in conflict.json()["detail"]


def test_rate_limit_returns_429_with_retry_headers() -> None:
    client, backend = _client_with_backend(rate_limit_limit=2, rate_limit_window=60.0)
    headers = {"X-Client-Id": "rate-client"}

    first = client.post("/api/chat", json={"message": "图书馆几点关门？"}, headers=headers)
    second = client.post("/api/chat", json={"message": "图书馆几点关门？"}, headers=headers)
    third = client.post("/api/chat", json={"message": "图书馆几点关门？"}, headers=headers)

    assert first.status_code == 200 and second.status_code == 200
    assert first.headers["X-RateLimit-Limit"] == "2"
    assert first.headers["X-RateLimit-Remaining"] == "1"
    assert second.headers["X-RateLimit-Remaining"] == "0"
    assert third.status_code == 429
    assert third.headers["Retry-After"]
    assert "限流" in third.json()["detail"]
    assert backend.stats()["rate_limit"]["algorithm"] == "sliding-window"


def test_concurrency_limit_returns_503_and_releases_slot() -> None:
    client, backend = _client_with_backend(max_concurrent=1)
    assert backend.try_acquire_slot()
    try:
        busy = client.post("/api/chat", json={"message": "图书馆几点关门？"})
        assert busy.status_code == 503
        assert busy.headers["Retry-After"] == "1"
    finally:
        backend.release_slot()

    ok = client.post("/api/chat", json={"message": "图书馆几点关门？"})
    assert ok.status_code == 200


def test_backend_endpoints_expose_audit_sessions_tasks_and_outbox() -> None:
    client, backend = _client_with_backend()
    response = client.post(
        "/api/chat",
        json={"message": "查一下我 2026-fall 的成绩"},
        headers={"X-Session-Id": "s-api", "X-User-Id": "u-api", "X-Request-Id": "req-api"},
    )
    assert response.status_code == 200
    task_id = response.json()["task_id"]

    system = client.get("/api/system").json()
    assert system["storage"]["driver"] == "sqlite"
    assert system["storage"]["tables"]["qa_messages"] == 2
    assert system["storage"]["tables"]["qa_tool_audit"] == 1
    assert system["storage"]["tables"]["qa_outbox"] >= 1
    assert system["cache"]["backend"] == "local-ttl-lru"
    assert system["idempotency"]["algorithm"] == "md5"

    audit = client.get("/api/audit", params={"tool": "query_grades", "session_id": "s-api"}).json()
    assert audit["count"] == 1
    assert audit["items"][0]["request_id"] == "req-api"
    assert audit["items"][0]["arguments"] == {"term": "2026-fall"}

    sessions = client.get("/api/sessions").json()
    assert any(item["session_id"] == "s-api" for item in sessions["items"])
    detail = client.get("/api/sessions/s-api").json()
    assert [message["role"] for message in detail["messages"]] == ["user", "assistant"]

    task = client.get(f"/api/tasks/{task_id}").json()
    assert task["status"] == "completed"
    assert task["event_count"] >= 3
    assert task["events"][-1]["type"] == "done"

    dispatched = client.post("/api/outbox/dispatch").json()
    assert dispatched["dispatched"] >= 1
    assert dispatched["pending"] == 0
    assert backend.stats()["storage"]["tables"]["qa_outbox"] >= 1


def test_stream_persists_completed_task_and_audit() -> None:
    client, _ = _client_with_backend()
    response = client.post(
        "/api/chat/stream",
        json={"message": "2026-09-15 有什么安排？"},
        headers={"X-Session-Id": "s-stream", "X-User-Id": "u-stream", "X-Request-Id": "req-stream"},
    )
    assert response.status_code == 200
    frames = [line for line in response.text.splitlines() if line.startswith("data: ")]
    first_event = json.loads(frames[0][6:])
    assert first_event["type"] == "meta"
    assert first_event["request_id"] == "req-stream"
    task_id = first_event["task_id"]

    task = client.get(f"/api/tasks/{task_id}").json()
    assert task["status"] == "completed"
    assert task["events"][-1]["type"] == "done"
    audit = client.get("/api/audit", params={"request_id": "req-stream"}).json()
    assert audit["count"] == 1 and audit["items"][0]["tool_name"] == "query_calendar"
    session = client.get("/api/sessions/s-stream").json()
    assert len(session["messages"]) == 2
