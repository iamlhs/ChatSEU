"""Lazy FastAPI and SSE endpoints over the bounded Agent runtime."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from threading import Lock
from typing import Protocol, cast

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import Field, field_validator

from chatseu.agent.runtime import (
    AgentResponse,
    ChatSEUAgent,
    SystemPromptVersion,
)
from chatseu.model_gateway import TransformersGateway
from chatseu.retrieval.documents import load_documents
from chatseu.retrieval.index import LocalRetriever
from chatseu.schemas import StrictModel
from chatseu.tools.registry import build_default_registry


class AgentRunner(Protocol):
    def run(self, query: str) -> AgentResponse:
        """Run one bounded request."""


class ChatRequest(StrictModel):
    message: str = Field(min_length=1, max_length=4096)

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class _LazyAgent:
    def __init__(
        self,
        agent: AgentRunner | None,
        factory: Callable[[], AgentRunner],
    ) -> None:
        self._agent = agent
        self._factory = factory
        self._lock = Lock()

    @property
    def loaded(self) -> bool:
        return self._agent is not None

    def get(self) -> AgentRunner:
        if self._agent is None:
            with self._lock:
                if self._agent is None:
                    self._agent = self._factory()
        return self._agent


def _default_agent() -> ChatSEUAgent:
    model_name = os.environ.get("CHATSEU_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
    adapter = os.environ.get("CHATSEU_ADAPTER")
    prompt_version = os.environ.get("CHATSEU_SYSTEM_PROMPT_VERSION", "v1")
    if prompt_version not in ("v1", "route_v2"):
        raise ValueError(f"unsupported system prompt version: {prompt_version}")
    manifest = Path(os.environ.get("CHATSEU_SOURCE_MANIFEST", "data/sources/manifest.yaml"))
    return ChatSEUAgent(
        TransformersGateway(
            model_name,
            adapter_path=Path(adapter) if adapter else None,
            load_in_4bit=True,
        ),
        build_default_registry(),
        LocalRetriever(load_documents(manifest)),
        system_prompt_version=cast(SystemPromptVersion, prompt_version),
    )


def _sse(event: str, payload: object) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


def _events(response: AgentResponse) -> Iterator[str]:
    yield _sse("metadata", {"status": response.status})
    if response.answer:
        yield _sse("token", {"text": response.answer})
    for trace in response.tool_trace:
        yield _sse("tool", trace.model_dump(mode="json"))
    for citation in response.citations:
        yield _sse("citation", citation.model_dump(mode="json"))
    yield _sse("done", response.model_dump(mode="json"))


def create_app(
    *,
    agent: AgentRunner | None = None,
    agent_factory: Callable[[], AgentRunner] = _default_agent,
) -> FastAPI:
    """Create an app with an injected test agent or lazy production factory."""

    holder = _LazyAgent(agent, agent_factory)
    application = FastAPI(title="ChatSEU-Align", version="0.1.0")

    @application.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "model_loaded": holder.loaded}

    @application.post("/v1/chat", response_model=AgentResponse)
    def chat(request: ChatRequest) -> AgentResponse:
        return holder.get().run(request.message)

    @application.post("/v1/chat/stream")
    def chat_stream(request: ChatRequest) -> StreamingResponse:
        def generate() -> Iterator[str]:
            try:
                yield from _events(holder.get().run(request.message))
            except Exception as exc:  # noqa: BLE001 - SSE must encode terminal failures.
                yield _sse("error", {"type": type(exc).__name__, "message": str(exc)})

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return application


app = create_app()
