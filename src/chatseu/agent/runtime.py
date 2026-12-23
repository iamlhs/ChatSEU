"""A small, explicit state machine for retrieval and campus tools."""

from __future__ import annotations

import json
from typing import Literal, TypeAlias

from pydantic import Field

from chatseu.agent.parser import (
    ActionParseError,
    DirectAction,
    ToolAction,
    parse_action,
)
from chatseu.model_gateway import ChatModel
from chatseu.retrieval.index import LocalRetriever
from chatseu.schemas import Evidence, StrictModel
from chatseu.tools.models import ToolResult
from chatseu.tools.registry import ToolRegistry


class ToolTrace(StrictModel):
    """One validated tool attempt exposed for evaluation and debugging."""

    name: str
    arguments: dict
    result: ToolResult


class AgentResponse(StrictModel):
    """Observable result of one bounded Agent run."""

    answer: str = Field(min_length=1)
    status: Literal["ok", "degraded"]
    citations: list[Evidence] = Field(default_factory=list)
    tool_trace: list[ToolTrace] = Field(default_factory=list)


SystemPromptVersion: TypeAlias = Literal["v1", "route_v2"]


def build_system_message(
    evidence: list[Evidence], *, version: SystemPromptVersion = "v1"
) -> str:
    """Render the evidence and tool-use contract shared by training and inference."""

    records = [
        {
            "doc_id": item.doc_id,
            "source_url": item.source_url,
            "text": item.text,
        }
        for item in evidence
    ]
    evidence_block = "Evidence:\n" + json.dumps(records, ensure_ascii=False)
    if version == "v1":
        return (
            "Answer using the supplied evidence and registered tools. "
            "Never invent tool results. For a tool call, emit only one JSON object "
            'with keys type="tool_call", name, and arguments. '
            + evidence_block
        )
    if version != "route_v2":
        raise ValueError(f"unsupported system prompt version: {version}")
    return (
        "Choose exactly one route: answer from evidence, call one registered tool, "
        "combine tool data with evidence, ask for a missing required argument, or "
        "refuse an unsafe request. Use tools for personal grades or schedules, a "
        "calendar lookup for a supplied date, and empty-room availability. A term "
        "alone is sufficient for query_grades; do not ask for a course. Ask for "
        "clarification only when a required tool argument is absent. After a "
        "tool-only request, answer only from its result and do not cite retrieved "
        "evidence. Cite [doc_id] only when evidence contributes to the answer. "
        "Never invent tool results. For a tool call, emit only one JSON object with "
        'keys type="tool_call", name, and arguments. '
        + evidence_block
    )


class ChatSEUAgent:
    """Retrieve evidence, validate model actions, and bound tool execution."""

    def __init__(
        self,
        model: ChatModel,
        registry: ToolRegistry,
        retriever: LocalRetriever,
        *,
        retrieval_k: int = 3,
        max_tool_calls: int = 2,
        system_prompt_version: SystemPromptVersion = "v1",
    ) -> None:
        if retrieval_k < 0:
            raise ValueError("retrieval_k must be non-negative")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be positive")
        if system_prompt_version not in ("v1", "route_v2"):
            raise ValueError(
                f"unsupported system prompt version: {system_prompt_version}"
            )
        self._model = model
        self._registry = registry
        self._retriever = retriever
        self._retrieval_k = retrieval_k
        self._max_tool_calls = max_tool_calls
        self._system_prompt_version = system_prompt_version

    def _system_message(self, evidence: list[Evidence]) -> str:
        return build_system_message(evidence, version=self._system_prompt_version)

    def _generate(self, messages: list[dict[str, str]]) -> str:
        return self._model.generate(list(messages), self._registry.schemas())

    def run(self, query: str) -> AgentResponse:
        """Execute the state machine and always return a serializable response."""

        if not query.strip():
            raise ValueError("query must not be empty")
        citations = self._retriever.search(query, k=self._retrieval_k)
        messages = [
            {"role": "system", "content": self._system_message(citations)},
            {"role": "user", "content": query.strip()},
        ]
        trace: list[ToolTrace] = []
        raw = self._generate(messages)

        try:
            action = parse_action(raw)
        except ActionParseError:
            messages.extend(
                [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            "Repair the previous output. Return either a normal answer "
                            "or exactly one valid JSON tool-call object."
                        ),
                    },
                ]
            )
            raw = self._generate(messages)
            try:
                action = parse_action(raw)
            except ActionParseError:
                return AgentResponse(
                    answer="The model did not produce a valid JSON action after one repair.",
                    status="degraded",
                    citations=citations,
                    tool_trace=trace,
                )

        while isinstance(action, ToolAction):
            if len(trace) >= self._max_tool_calls:
                return AgentResponse(
                    answer="The request stopped at the configured tool-call limit.",
                    status="degraded",
                    citations=citations,
                    tool_trace=trace,
                )
            result = self._registry.execute(action.name, action.arguments)
            trace.append(
                ToolTrace(name=action.name, arguments=action.arguments, result=result)
            )
            if not result.ok:
                return AgentResponse(
                    answer=(
                        f"The requested operation could not be completed "
                        f"({result.error_code})."
                    ),
                    status="degraded",
                    citations=citations,
                    tool_trace=trace,
                )
            messages.extend(
                [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "tool",
                        "content": json.dumps(
                            result.model_dump(mode="json"), ensure_ascii=False
                        ),
                    },
                ]
            )
            raw = self._generate(messages)
            try:
                action = parse_action(raw)
            except ActionParseError:
                return AgentResponse(
                    answer="The model produced an invalid action after tool execution.",
                    status="degraded",
                    citations=citations,
                    tool_trace=trace,
                )

        assert isinstance(action, DirectAction)
        return AgentResponse(
            answer=action.content,
            status="ok",
            citations=citations,
            tool_trace=trace,
        )
