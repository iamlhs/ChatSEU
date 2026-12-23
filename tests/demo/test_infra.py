"""Tests for the demo backend infrastructure: cache, limiter, SQLite, idempotency, recovery, outbox."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from chatseu.demo.engine import DemoConfig, DemoEngine
from chatseu.demo.infra.cache import (
    LocalRateLimiter,
    RedisCache,
    RedisRateLimiter,
    TTLCache,
)
from chatseu.demo.infra.service import BackendService, BackendSettings


def test_ttl_cache_evicts_lru_and_expires() -> None:
    cache = TTLCache(max_entries=2, default_ttl=10.0)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # refresh a, so b becomes the LRU entry
    cache.set("c", 3)

    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    stats = cache.stats()
    assert stats["evictions"] == 1
    assert stats["hits"] >= 2

    cache.set("short", "lived", ttl=0.01)
    time.sleep(0.03)
    assert cache.get("short") is None
    assert cache.stats()["expired"] >= 1


def test_ttl_cache_single_flight_loads_once_under_concurrency() -> None:
    cache = TTLCache(default_ttl=10.0)
    calls = 0
    calls_lock = threading.Lock()

    def loader() -> str:
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.05)
        return "loaded"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: cache.get_or_set("hot-key", loader), range(8)))

    assert results == ["loaded"] * 8
    assert calls == 1
    assert cache.stats()["singleflight_loads"] == 1


def test_local_sliding_window_rate_limiter_allows_then_denies_and_refills() -> None:
    limiter = LocalRateLimiter()

    first = limiter.allow("client-a", limit=2, window=0.15)
    second = limiter.allow("client-a", limit=2, window=0.15)
    denied = limiter.allow("client-a", limit=2, window=0.15)

    assert first.allowed and first.remaining == 1
    assert second.allowed and second.remaining == 0
    assert not denied.allowed and denied.retry_after > 0

    time.sleep(0.18)
    assert limiter.allow("client-a", limit=2, window=0.15).allowed

    other = limiter.allow("client-b", limit=1, window=10)
    assert other.allowed and other.remaining == 0


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.eval_calls: list[list[str]] = []

    def get(self, key: str):
        return self.store.get(key)

    def set(self, key: str, value: str, ex: int | None = None, nx: bool = False):
        if nx and key in self.store:
            return False
        self.store[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    def delete(self, key: str):
        self.store.pop(key, None)

    def eval(self, script: str, numkeys: int, key: str, *args: str):
        self.eval_calls.append([key, *[str(item) for item in args]])
        # allow/deny, remaining, reset_ms, retry_ms
        return [1, 3, 1_700_000_060_000, 60_000]


def test_redis_cache_adapter_round_trip_and_ttl() -> None:
    client = _FakeRedis()
    cache = RedisCache(client, namespace="test", default_ttl=60)

    cache.set("k", {"answer": "你好"}, ttl=30)
    assert client.ttls["test:cache:k"] == 30
    assert cache.get("k") == {"answer": "你好"}
    assert cache.get("missing") is None
    cache.delete("k")
    assert cache.get("k") is None


def test_redis_rate_limiter_uses_atomic_lua_script() -> None:
    client = _FakeRedis()
    limiter = RedisRateLimiter(client, namespace="test")

    decision = limiter.allow("user-1", limit=5, window=60)

    assert decision.allowed and decision.remaining == 3 and decision.limit == 5
    key, now_ms, window_ms, limit, member = client.eval_calls[0]
    assert key == "test:rl:user-1"
    assert window_ms == "60000" and limit == "5" and ":" in member


def _service(tmp_path, **overrides) -> BackendService:
    settings = BackendSettings(
        state_db=str(tmp_path / "state.sqlite3"),
        redis_url="",
        idempotency_ttl=60.0,
        outbox_poll_interval=10.0,
        **overrides,
    )
    return BackendService(settings)


def test_sqlite_persistence_checkpoint_and_restart_recovery(tmp_path) -> None:
    service = _service(tmp_path)
    begin = service.begin_request(
        request_id="req-1",
        idempotency_key="idem-1",
        fingerprint="fp-1",
        user_id="u1",
        session_id="s1",
        message="图书馆几点关门？",
        route="rag",
        mode="local",
        model="local-rule-rag",
    )
    assert begin.outcome == "started"
    service.checkpoint_stream(begin.task_id, partial_answer="根据校园知识库", events=[{"type": "token", "text": "根据校园知识库"}])

    # Simulate process restart with a fresh store on the same SQLite file.
    restarted = _service(tmp_path)
    recovered = restarted.recover_on_startup()
    assert len(recovered) == 1
    task = restarted.get_task(begin.task_id)
    assert task is not None and task["status"] == "interrupted"
    assert task["error"] == "recovered_after_restart"
    assert task["partial_answer"] == "根据校园知识库"
    request = restarted.store.get_request("req-1")
    assert request is not None and request["status"] == "interrupted"
    assert restarted.store.count_messages("s1") == 1  # user message survived restart

    retry = restarted.begin_request(
        request_id="req-1",
        idempotency_key="idem-1",
        fingerprint="fp-1",
        user_id="u1",
        session_id="s1",
        message="图书馆几点关门？",
        route="rag",
        mode="local",
        model="local-rule-rag",
    )
    assert retry.outcome == "started" and retry.task_id != begin.task_id
    restarted.close()
    service.close()


def test_idempotency_md5_replay_conflict_and_in_flight(tmp_path) -> None:
    service = _service(tmp_path)
    fingerprint = service.fingerprint(user_id="u1", session_id="s1", intent="tool", message="查一下我 2026-fall 的成绩")
    assert fingerprint == service.fingerprint(user_id="u1", session_id="s1", intent="tool", message="  查一下我   2026-FALL 的成绩 ")

    first = service.begin_request(
        request_id="req-1",
        idempotency_key="idem-1",
        fingerprint=fingerprint,
        user_id="u1",
        session_id="s1",
        message="查一下我 2026-fall 的成绩",
        route="tool",
        mode="local",
        model="local-rule-rag",
    )
    assert first.outcome == "started"

    in_flight = service.begin_request(
        request_id="req-2",
        idempotency_key="idem-1",
        fingerprint=fingerprint,
        user_id="u1",
        session_id="s1",
        message="查一下我 2026-fall 的成绩",
        route="tool",
        mode="local",
        model="local-rule-rag",
    )
    assert in_flight.outcome == "in_flight"

    conflict = service.begin_request(
        request_id="req-3",
        idempotency_key="idem-1",
        fingerprint=service.fingerprint(user_id="u1", session_id="s1", intent="tool", message="另一个问题"),
        user_id="u1",
        session_id="s1",
        message="另一个问题",
        route="tool",
        mode="local",
        model="local-rule-rag",
    )
    assert conflict.outcome == "conflict"

    response = {"answer": "成绩如下", "status": "ok", "mode": "local", "model": "local-rule-rag", "route": "tool", "citations": [], "tool_trace": []}
    events = [{"type": "meta", "route": "tool"}, {"type": "token", "text": "成绩如下"}, {"type": "done", "answer": "成绩如下"}]
    service.complete_stream(
        request_id="req-1",
        task_id=first.task_id,
        session_id="s1",
        user_id="u1",
        response=response,
        events=events,
        latency_ms=12,
    )

    replay = service.begin_request(
        request_id="req-4",
        idempotency_key="idem-1",
        fingerprint=fingerprint,
        user_id="u1",
        session_id="s1",
        message="查一下我 2026-fall 的成绩",
        route="tool",
        mode="local",
        model="local-rule-rag",
    )
    assert replay.outcome == "replay"
    assert replay.response["answer"] == "成绩如下"
    assert replay.events == events
    service.close()


def test_completion_persists_messages_tool_audit_and_outbox(tmp_path) -> None:
    service = _service(tmp_path)
    begin = service.begin_request(
        request_id="req-tool",
        idempotency_key=None,
        fingerprint="fp",
        user_id="u1",
        session_id="s1",
        message="2026-09-15 有什么安排？",
        route="tool",
        mode="local",
        model="local-rule-rag",
    )
    tool_event = {
        "type": "tool",
        "name": "query_calendar",
        "arguments": {"date": "2026-09-15"},
        "ok": True,
        "observation": "ok",
        "data": [{"date": "2026-09-15", "event": "选课调整截止"}],
        "error_code": None,
        "message": None,
        "provenance": "synthetic_mock",
    }
    response = {
        "answer": "2026-09-15 选课调整截止",
        "status": "ok",
        "mode": "local",
        "model": "local-rule-rag",
        "route": "tool",
        "citations": [],
        "tool_trace": [tool_event],
        "request_id": "req-tool",
        "session_id": "s1",
        "task_id": begin.task_id,
    }
    events = [{"type": "meta", "route": "tool"}, tool_event, {"type": "done", "answer": response["answer"]}]
    service.complete_stream(
        request_id="req-tool",
        task_id=begin.task_id,
        session_id="s1",
        user_id="u1",
        response=response,
        events=events,
        latency_ms=25,
    )

    session = service.store.get_session("s1")
    assert session is not None and len(session["messages"]) == 2
    assert session["messages"][0]["role"] == "user"
    assert session["messages"][1]["role"] == "assistant"
    assert session["messages"][1]["content"] == response["answer"]

    audit = service.audit(tool="query_calendar", session_id="s1")
    assert len(audit) == 1
    assert audit[0]["arguments"] == {"date": "2026-09-15"}
    assert audit[0]["result"]["provenance"] == "synthetic_mock"
    assert service.audit(request_id="req-tool")[0]["tool_name"] == "query_calendar"

    pending = service.store.outbox_pending()
    assert len(pending) == 1 and pending[0]["event_type"] == "chat.completed"
    published: list[dict] = []
    service.set_outbox_publisher(published.append, "test")
    assert service.dispatch_outbox_once() == 1
    assert published[0]["payload"]["request_id"] == "req-tool"
    assert service.store.outbox_pending() == []
    service.close()


def test_rag_retrieval_uses_versioned_cache_and_invalidates_on_manifest_change(tmp_path) -> None:
    source = tmp_path / "library.md"
    source.write_text("# 图书馆\n图书馆开放时间：周一至周五 08:00—22:00，闭馆前请归还图书。", encoding="utf-8")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "sources:\n"
        "  - key: library\n"
        "    url: https://example.edu/library\n"
        "    retrieved_at: '2026-08-23'\n"
        "    path: library.md\n",
        encoding="utf-8",
    )
    cache = TTLCache(max_entries=16, default_ttl=60.0)
    engine = DemoEngine(DemoConfig(force_local=True, stream_delay=0), manifest_path=manifest, cache=cache, cache_ttl=60.0)
    calls = 0
    original = engine._select_evidence_uncached  # noqa: SLF001

    def counted(query: str, limit: int):
        nonlocal calls
        calls += 1
        return original(query, limit)

    engine._select_evidence_uncached = counted  # type: ignore[method-assign]
    first = engine.select_evidence("图书馆几点关门？")
    second = engine.select_evidence("图书馆几点关门？")
    assert first == second and calls == 1
    assert cache.stats()["sets"] == 1 and cache.stats()["hits"] >= 1

    stat = manifest.stat()
    os.utime(manifest, (stat.st_atime, stat.st_mtime + 10))
    engine.select_evidence("图书馆几点关门？")
    assert calls == 2  # manifest version changed -> cache key changed -> invalidated
    service = BackendService(BackendSettings(state_db=":memory:"))
    assert "storage" in service.stats() and service.stats()["cache"]["backend"] == "local-ttl-lru"
    service.close()
