"""Behavioral tests for paired tool/rag-tool SFT hard negatives."""

from __future__ import annotations

import json

from chatseu.data.build_hard_negatives import build_routing_hard_negatives


def test_hard_negatives_are_deterministic_minimal_pairs() -> None:
    rows = build_routing_hard_negatives(seed=42, pairs=8)

    assert rows == build_routing_hard_negatives(seed=42, pairs=8)
    assert len(rows) == 16
    for index in range(0, len(rows), 2):
        tool_only, rag_tool = rows[index : index + 2]
        assert tool_only.template_family.endswith("_tool")
        assert rag_tool.template_family.endswith("_rag_tool")
        assert tool_only.tool_calls == rag_tool.tool_calls
        assert tool_only.evidence == rag_tool.evidence
        assert tool_only.evidence
        assert "[" not in tool_only.messages[-1].content
        assert "[" in rag_tool.messages[-1].content
        assert rag_tool.messages[0].content.startswith(tool_only.messages[0].content)


def test_hard_negative_tool_observations_use_runtime_schema() -> None:
    rows = build_routing_hard_negatives(seed=7, pairs=4)

    for row in rows:
        tool_messages = [message for message in row.messages if message.role == "tool"]
        assert len(tool_messages) == 1
        result = json.loads(tool_messages[0].content)
        assert result["ok"] is True
        assert result["provenance"] == "synthetic_mock"
        assert row.messages[-1].role == "assistant"
