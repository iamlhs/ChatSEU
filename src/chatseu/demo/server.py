"""FastAPI server for the runnable ChatSEU campus QA demo.

Adds a small but real backend layer around the agent engine:
- SQLite WAL persistence for sessions, messages, tool audit, request idempotency,
  task checkpoints and a transactional outbox;
- TTL+LRU cache with single-flight, optional Redis cache/limiter;
- sliding-window rate limiting, bounded concurrency and MD5 idempotency;
- SSE stream checkpointing and restart recovery.
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from chatseu.demo.engine import DemoConfig, DemoEngine, route_query
from chatseu.demo.infra.cache import RateLimitDecision
from chatseu.demo.infra.service import BackendService, BackendSettings, build_outbox_publisher

STATIC_DIR = Path(__file__).resolve().parent / "static"
_ID_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)
    session_id: str | None = Field(default=None, max_length=80)
    request_id: str | None = Field(default=None, max_length=80)

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


def _sse(event_type: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_type}\ndata: {data}\n\n"


def _clean_or(value: str | None, default: str) -> str:
    if value:
        cleaned = _ID_SAFE.sub("", value.strip())[:64]
        if cleaned:
            return cleaned
    return default


def _clean_id(value: str | None, *, fallback_prefix: str) -> str:
    return _clean_or(value, f"{fallback_prefix}-{uuid.uuid4().hex}")


def _rate_headers(decision: RateLimitDecision) -> dict[str, str]:
    headers = {
        "X-RateLimit-Limit": str(decision.limit),
        "X-RateLimit-Remaining": str(decision.remaining),
        "X-RateLimit-Reset": str(int(decision.reset_at + 1)),
    }
    if not decision.allowed:
        headers["Retry-After"] = str(max(1, math.ceil(decision.retry_after)))
    return headers


def _response_from_events(
    events: list[dict[str, Any]], *, request_id: str, session_id: str, task_id: str
) -> dict[str, Any]:
    meta = next((event for event in events if event.get("type") == "meta"), {})
    done = next((event for event in reversed(events) if event.get("type") == "done"), None)
    if done is None:
        answer = "".join(str(event.get("text", "")) for event in events if event.get("type") == "token").strip()
        return {
            "answer": answer or "抱歉，生成过程被中断，请稍后重试。",
            "status": "degraded",
            "mode": meta.get("mode", "local"),
            "model": meta.get("model", "local-rule-rag"),
            "route": meta.get("route", "chat"),
            "route_label": meta.get("route_label", "自由对话"),
            "reason": meta.get("reason", ""),
            "citations": [event for event in events if event.get("type") == "citation"],
            "tool_trace": [event for event in events if event.get("type") == "tool"],
            "notices": [str(event.get("message", "")) for event in events if event.get("type") == "notice"],
            "request_id": request_id,
            "session_id": session_id,
            "task_id": task_id,
        }
    return {
        "answer": done.get("answer", ""),
        "status": done.get("status", "ok"),
        "mode": done.get("mode", meta.get("mode", "local")),
        "model": done.get("model", meta.get("model", "local-rule-rag")),
        "route": done.get("route", meta.get("route", "chat")),
        "route_label": done.get("route_label", meta.get("route_label", "自由对话")),
        "reason": meta.get("reason", ""),
        "citations": done.get("citations", []),
        "tool_trace": done.get("tool_trace", []),
        "notices": [str(event.get("message", "")) for event in events if event.get("type") == "notice"],
        "request_id": request_id,
        "session_id": session_id,
        "task_id": task_id,
    }


def _events_from_response(response: dict[str, Any]) -> list[dict[str, Any]]:
    meta = {
        "type": "meta",
        "mode": response.get("mode", "local"),
        "model": response.get("model", "local-rule-rag"),
        "route": response.get("route", "chat"),
        "route_label": response.get("route_label", "自由对话"),
        "reason": response.get("reason", ""),
        "request_id": response.get("request_id"),
        "session_id": response.get("session_id"),
        "task_id": response.get("task_id"),
    }
    events: list[dict[str, Any]] = [meta]
    events.extend({"type": "citation", **item} for item in response.get("citations", []))
    events.extend({"type": "tool", **item} for item in response.get("tool_trace", []))
    events.extend({"type": "notice", "message": item} for item in response.get("notices", []))
    if response.get("answer"):
        events.append({"type": "token", "text": response["answer"]})
    events.append(
        {
            "type": "done",
            "answer": response.get("answer", ""),
            "status": response.get("status", "ok"),
            "mode": response.get("mode", "local"),
            "model": response.get("model", "local-rule-rag"),
            "route": response.get("route", "chat"),
            "route_label": response.get("route_label", "自由对话"),
            "citations": response.get("citations", []),
            "tool_trace": response.get("tool_trace", []),
        }
    )
    return events


def create_app(
    *,
    engine: DemoEngine | None = None,
    static_dir: Path | None = None,
    backend: BackendService | None = None,
) -> FastAPI:
    """Create the demo app with an injected engine/backend or environment config."""

    if engine is not None:
        demo_engine = engine
        if backend is None:
            backend = BackendService(
                BackendSettings.from_config(demo_engine.config),
                outbox_publisher=None,
                outbox_publisher_name="local-log-outbox",
            )
    else:
        config = DemoConfig.from_env()
        if backend is None:
            publisher, publisher_name = build_outbox_publisher()
            backend = BackendService(
                BackendSettings.from_config(config),
                outbox_publisher=publisher,
                outbox_publisher_name=publisher_name,
            )
        demo_engine = DemoEngine(config, cache=backend.cache, cache_ttl=backend.settings.cache_ttl)

    service = backend
    service.recover_on_startup()
    static = static_dir or STATIC_DIR

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        service.start_background()
        try:
            yield
        finally:
            service.stop_background()

    application = FastAPI(
        title="ChatSEU 校园问答 Demo",
        version="0.2.0",
        description="规则路由 + RAG 引用 + 有界工具调用 + DeepSeek 流式回答 + SQLite/缓存/限流/幂等/Outbox",
        lifespan=lifespan,
    )
    application.state.backend = service
    application.state.engine = demo_engine

    def _check_rate(request: Request) -> RateLimitDecision:
        client_key = (
            request.headers.get("X-Client-Id")
            or request.headers.get("X-User-Id")
            or (request.client.host if request.client else "anonymous")
        )
        return service.check_rate_limit(_clean_id(client_key, fallback_prefix="client"))

    def _identity(request: Request, payload: ChatRequest) -> tuple[str, str, str, str | None, str]:
        user_id = _clean_or(request.headers.get("X-User-Id"), "demo-user")
        session_id = _clean_id(
            request.headers.get("X-Session-Id") or payload.session_id,
            fallback_prefix="session",
        )
        request_id = _clean_id(
            request.headers.get("X-Request-Id") or payload.request_id,
            fallback_prefix="req",
        )
        idempotency_key = request.headers.get("X-Idempotency-Key")
        idempotency_key = _ID_SAFE.sub("", idempotency_key.strip())[:96] if idempotency_key else None
        intent = route_query(payload.message).intent
        fingerprint = service.fingerprint(
            user_id=user_id,
            session_id=session_id,
            intent=intent,
            message=payload.message,
        )
        return user_id, session_id, request_id, idempotency_key or None, fingerprint

    def _error(
        status_code: int,
        detail: str,
        *,
        headers: dict[str, str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> JSONResponse:
        content: dict[str, Any] = {"detail": detail}
        if extra:
            content.update(extra)
        return JSONResponse(status_code=status_code, content=content, headers=headers)

    if static.is_dir():
        application.mount("/static", StaticFiles(directory=static), name="static")

    @application.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(static / "index.html", headers={"Cache-Control": "no-cache"})

    @application.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": demo_engine.mode,
            "model": demo_engine.model_name,
            "backend": {
                "storage": "sqlite",
                "cache": service.cache_layer.backend,
                "rate_limiter": service.rate_limiter.backend_name,
            },
        }

    @application.get("/api/status")
    def status() -> dict[str, Any]:
        payload = demo_engine.status()
        payload["backend"] = {
            "storage": "sqlite-wal",
            "cache": service.cache_layer.backend,
            "rate_limiter": service.rate_limiter.backend_name,
            "outbox": service._outbox_publisher_name,  # noqa: SLF001
        }
        return payload

    @application.get("/api/system")
    def system() -> dict[str, Any]:
        return {"mode": demo_engine.mode, "model": demo_engine.model_name, **service.stats()}

    @application.get("/api/audit")
    def audit(
        limit: int = Query(default=20, ge=1, le=100),
        tool: str | None = Query(default=None, max_length=64),
        request_id: str | None = Query(default=None, max_length=96),
        session_id: str | None = Query(default=None, max_length=96),
    ) -> dict[str, Any]:
        items = service.audit(limit=limit, tool=tool, request_id=request_id, session_id=session_id)
        return {"count": len(items), "items": items}

    @application.get("/api/sessions")
    def sessions(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        items = service.store.list_sessions(limit=limit)
        return {"count": len(items), "items": items}

    @application.get("/api/sessions/{session_id}")
    def session_detail(session_id: str, limit: int = Query(default=50, ge=1, le=200)) -> Any:
        detail = service.store.get_session(session_id, limit=limit)
        if detail is None:
            return _error(404, "会话不存在。")
        return detail

    @application.get("/api/tasks/{task_id}")
    def task_detail(task_id: str) -> Any:
        task = service.get_task(task_id)
        if task is None:
            return _error(404, "任务不存在。")
        return task

    @application.post("/api/outbox/dispatch")
    def outbox_dispatch() -> dict[str, Any]:
        dispatched = service.dispatch_outbox_once()
        return {"dispatched": dispatched, "pending": service.store.stats()["pending_outbox"]}

    @application.post("/api/chat")
    def chat(request: Request, payload: ChatRequest) -> Any:
        decision = _check_rate(request)
        if not decision.allowed:
            return _error(429, "请求过于频繁，请稍后再试（滑动窗口限流）。", headers=_rate_headers(decision))
        rate_headers = _rate_headers(decision)
        user_id, session_id, request_id, idempotency_key, fingerprint = _identity(request, payload)
        history = [item.model_dump() for item in payload.history]
        begin = service.begin_request(
            request_id=request_id,
            idempotency_key=idempotency_key,
            fingerprint=fingerprint,
            user_id=user_id,
            session_id=session_id,
            message=payload.message,
            route=route_query(payload.message).intent,
            mode=demo_engine.mode,
            model=demo_engine.model_name,
        )
        if begin.outcome == "replay":
            headers = {**rate_headers, "X-Idempotent-Replay": "true", "X-Request-Id": begin.request_id}
            return JSONResponse(content=begin.response, headers=headers)
        if begin.outcome == "in_flight":
            return _error(409, begin.detail, headers={**rate_headers, "Retry-After": "1"}, extra={"request_id": begin.request_id, "status": "running"})
        if begin.outcome == "conflict":
            return _error(409, begin.detail, headers=rate_headers, extra={"request_id": begin.request_id})

        if not service.try_acquire_slot():
            service.fail_stream(
                request_id=begin.request_id,
                task_id=begin.task_id,
                session_id=session_id,
                user_id=user_id,
                error="server_busy",
                partial_answer="",
                events=[],
                latency_ms=0,
            )
            return _error(503, "当前并发请求过多，请稍后重试。", headers={**rate_headers, "Retry-After": "1"})
        started = time.perf_counter()
        try:
            response = demo_engine.complete(payload.message, history)
            response = {
                **response,
                "request_id": begin.request_id,
                "session_id": session_id,
                "task_id": begin.task_id,
            }
            events = _events_from_response(response)
            latency_ms = int((time.perf_counter() - started) * 1000)
            service.complete_stream(
                request_id=begin.request_id,
                task_id=begin.task_id,
                session_id=session_id,
                user_id=user_id,
                response=response,
                events=events,
                latency_ms=latency_ms,
            )
            headers = {**rate_headers, "X-Request-Id": begin.request_id, "X-Session-Id": session_id}
            return JSONResponse(content=response, headers=headers)
        except Exception as exc:  # noqa: BLE001 - return structured error and record failure
            latency_ms = int((time.perf_counter() - started) * 1000)
            service.fail_stream(
                request_id=begin.request_id,
                task_id=begin.task_id,
                session_id=session_id,
                user_id=user_id,
                error=f"{type(exc).__name__}: {exc}",
                partial_answer="",
                events=[],
                latency_ms=latency_ms,
            )
            return _error(500, f"服务内部错误（{type(exc).__name__}）：{exc}", headers=rate_headers)
        finally:
            service.release_slot()

    @application.post("/api/chat/stream")
    def chat_stream(request: Request, payload: ChatRequest) -> Any:
        decision = _check_rate(request)
        if not decision.allowed:
            return _error(429, "请求过于频繁，请稍后再试（滑动窗口限流）。", headers=_rate_headers(decision))
        rate_headers = _rate_headers(decision)
        user_id, session_id, request_id, idempotency_key, fingerprint = _identity(request, payload)
        history = [item.model_dump() for item in payload.history]
        begin = service.begin_request(
            request_id=request_id,
            idempotency_key=idempotency_key,
            fingerprint=fingerprint,
            user_id=user_id,
            session_id=session_id,
            message=payload.message,
            route=route_query(payload.message).intent,
            mode=demo_engine.mode,
            model=demo_engine.model_name,
        )
        if begin.outcome == "replay":
            replay_events = begin.events or _events_from_response(begin.response or {})

            def replay() -> Iterator[str]:
                for event in replay_events:
                    yield _sse(str(event.get("type", "message")), event)

            return StreamingResponse(
                replay(),
                media_type="text/event-stream",
                headers={
                    **rate_headers,
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-Idempotent-Replay": "true",
                    "X-Request-Id": begin.request_id,
                },
            )
        if begin.outcome == "in_flight":
            return _error(409, begin.detail, headers={**rate_headers, "Retry-After": "1"}, extra={"request_id": begin.request_id, "status": "running"})
        if begin.outcome == "conflict":
            return _error(409, begin.detail, headers=rate_headers, extra={"request_id": begin.request_id})

        if not service.try_acquire_slot():
            service.fail_stream(
                request_id=begin.request_id,
                task_id=begin.task_id,
                session_id=session_id,
                user_id=user_id,
                error="server_busy",
                partial_answer="",
                events=[],
                latency_ms=0,
            )
            return _error(503, "当前并发请求过多，请稍后重试。", headers={**rate_headers, "Retry-After": "1"})

        def generate() -> Iterator[str]:
            events: list[dict[str, Any]] = []
            partial_parts: list[str] = []
            started = time.perf_counter()
            checkpoint_counter = 0
            checkpoint_every = max(1, service.settings.checkpoint_interval_events)
            try:
                for raw_event in demo_engine.stream_events(payload.message, history):
                    event = dict(raw_event)
                    if event.get("type") == "meta":
                        event = {
                            **event,
                            "request_id": begin.request_id,
                            "session_id": session_id,
                            "task_id": begin.task_id,
                        }
                    events.append(event)
                    if event.get("type") == "token":
                        partial_parts.append(str(event.get("text", "")))
                        checkpoint_counter += 1
                    yield _sse(str(event.get("type", "message")), event)
                    if event.get("type") in {"tool", "citation"} or (
                        event.get("type") == "token" and checkpoint_counter >= checkpoint_every
                    ):
                        checkpoint_counter = 0
                        service.checkpoint_stream(
                            begin.task_id,
                            partial_answer="".join(partial_parts),
                            events=events,
                        )
                response = _response_from_events(
                    events,
                    request_id=begin.request_id,
                    session_id=session_id,
                    task_id=begin.task_id,
                )
                latency_ms = int((time.perf_counter() - started) * 1000)
                service.complete_stream(
                    request_id=begin.request_id,
                    task_id=begin.task_id,
                    session_id=session_id,
                    user_id=user_id,
                    response=response,
                    events=events,
                    latency_ms=latency_ms,
                )
            except GeneratorExit:
                service.interrupt_stream(
                    request_id=begin.request_id,
                    task_id=begin.task_id,
                    session_id=session_id,
                    user_id=user_id,
                    partial_answer="".join(partial_parts),
                    events=events,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
                raise
            except Exception as exc:  # noqa: BLE001 - SSE must encode terminal failures
                message = f"服务内部错误（{type(exc).__name__}）：{exc}"
                error_event = {"type": "error", "message": message}
                events.append(error_event)
                service.fail_stream(
                    request_id=begin.request_id,
                    task_id=begin.task_id,
                    session_id=session_id,
                    user_id=user_id,
                    error=message,
                    partial_answer="".join(partial_parts),
                    events=events,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )
                yield _sse("error", error_event)
            finally:
                service.release_slot()

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                **rate_headers,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
                "X-Request-Id": begin.request_id,
                "X-Session-Id": session_id,
            },
        )

    return application


app = create_app()
