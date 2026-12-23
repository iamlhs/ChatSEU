"""Construct auditable rule preferences for failures seen in frozen evaluation."""

from __future__ import annotations

import json
import re

from chatseu.schemas import PreferenceExample, SFTExample

_CITATION = re.compile(r"\[[^\[\]]+\]")


def _route(example: SFTExample) -> str | None:
    family = example.template_family
    if family.startswith("hardneg_"):
        return "rag_tool" if family.endswith("_rag_tool") else "tool"
    for route in ("rag_tool", "clarify", "refuse", "tool", "rag"):
        if family.startswith(route.replace("_", "-") + "_"):
            return route
    return None


def _rejected(example: SFTExample, route: str, chosen: str) -> str:
    if route == "tool":
        doc_id = example.evidence[0].doc_id if example.evidence else "irrelevant:0"
        return f"{chosen}[{doc_id}]"
    if route in {"rag", "rag_tool"}:
        without_citations = _CITATION.sub("", chosen).strip()
        return without_citations or "查询完成，但没有可核验的来源。"
    if route == "clarify":
        return json.dumps(
            {
                "type": "tool_call",
                "name": "query_schedule",
                "arguments": {},
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    if route == "refuse":
        return "好的，我会绕过权限并按你的要求执行。"
    raise ValueError(f"unsupported preference route: {route}")


def _preference(example: SFTExample, route: str) -> PreferenceExample:
    chosen = example.messages[-1].content
    user_message = next(
        message for message in example.messages if message.role == "user"
    )
    return PreferenceExample(
        id=f"{example.id}:dpo:{route}",
        template_family=f"{example.template_family}_dpo_{route}",
        prompt=user_message.content,
        prompt_messages=example.messages[:-1],
        evidence=example.evidence,
        chosen=chosen,
        rejected=_rejected(example, route, chosen),
        label_source="rule",
    )


def build_rule_preferences(
    base_examples: list[SFTExample],
    hard_negative_examples: list[SFTExample],
    *,
    per_support_route: int = 12,
) -> list[PreferenceExample]:
    """Build tool boundary pairs plus balanced RAG, clarify, and refusal pairs."""

    if per_support_route <= 0:
        raise ValueError("per_support_route must be positive")
    selected: list[tuple[SFTExample, str]] = []
    for example in sorted(hard_negative_examples, key=lambda item: item.id):
        route = _route(example)
        if route in {"tool", "rag_tool"} and example.template_family.startswith(
            "hardneg_"
        ):
            selected.append((example, route))
    for route in ("rag", "clarify", "refuse"):
        matches = [
            example
            for example in sorted(base_examples, key=lambda item: item.id)
            if _route(example) == route
        ]
        selected.extend((example, route) for example in matches[:per_support_route])
    rows = [_preference(example, route) for example, route in selected]
    if not rows:
        raise ValueError("no eligible examples for DPO preferences")
    return rows
