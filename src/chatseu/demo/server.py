"""FastAPI server for the runnable ChatSEU campus QA demo."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from chatseu.demo.engine import DemoConfig, DemoEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)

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


def create_app(
    *,
    engine: DemoEngine | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    """Create the demo app with an injected engine or environment config."""

    demo_engine = engine or DemoEngine(DemoConfig.from_env())
    static = static_dir or STATIC_DIR
    application = FastAPI(
        title="ChatSEU 校园问答 Demo",
        version="0.1.0",
        description="规则路由 + RAG 引用 + 有界工具调用 + DeepSeek 流式回答",
    )

    if static.is_dir():
        application.mount("/static", StaticFiles(directory=static), name="static")

    @application.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(static / "index.html", headers={"Cache-Control": "no-cache"})

    @application.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "mode": demo_engine.mode, "model": demo_engine.model_name}

    @application.get("/api/status")
    def status() -> dict[str, Any]:
        return demo_engine.status()

    @application.post("/api/chat")
    def chat(request: ChatRequest) -> dict[str, Any]:
        history = [item.model_dump() for item in request.history]
        return demo_engine.complete(request.message, history)

    @application.post("/api/chat/stream")
    def chat_stream(request: ChatRequest) -> StreamingResponse:
        history = [item.model_dump() for item in request.history]

        def generate() -> Iterator[str]:
            try:
                for event in demo_engine.stream_events(request.message, history):
                    yield _sse(str(event.get("type", "message")), event)
            except Exception as exc:  # noqa: BLE001 - SSE must encode terminal failures.
                yield _sse(
                    "error",
                    {"type": "error", "message": f"服务内部错误（{type(exc).__name__}）：{exc}"},
                )

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    return application


app = create_app()
