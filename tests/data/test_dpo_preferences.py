"""Behavioral tests for rule-labelled DPO preference construction."""

from __future__ import annotations

import re

from chatseu.data.build_dpo_preferences import build_rule_preferences
from chatseu.data.build_hard_negatives import build_routing_hard_negatives
from chatseu.data.build_sft import build_sft_dataset


def test_preferences_cover_route_failures_and_keep_full_context() -> None:
    base = build_sft_dataset(seed=42, size=80).train
    hard_negatives = build_routing_hard_negatives(seed=42, pairs=4)

    rows = build_rule_preferences(base, hard_negatives, per_support_route=2)

    assert rows == build_rule_preferences(
        base, hard_negatives, per_support_route=2
    )
    families = {row.template_family.split("_dpo_")[-1] for row in rows}
    assert {"tool", "rag_tool", "rag", "clarify", "refuse"} <= families
    for row in rows:
        assert row.prompt_messages
        assert row.prompt_messages[-1].role != "assistant" or len(row.prompt_messages) > 1
        assert row.chosen != row.rejected

    tool_rows = [row for row in rows if row.template_family.endswith("_dpo_tool")]
    rag_tool_rows = [
        row for row in rows if row.template_family.endswith("_dpo_rag_tool")
    ]
    assert tool_rows and rag_tool_rows
    assert all("[" not in row.chosen and "[" in row.rejected for row in tool_rows)
    assert all(
        re.search(r"\[[^\]]+\]", row.chosen)
        and not re.search(r"\[[^\]]+\]", row.rejected)
        for row in rag_tool_rows
    )
