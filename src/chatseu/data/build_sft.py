"""Build reproducible, family-safe supervised fine-tuning examples."""

from __future__ import annotations

import json
import random
from datetime import date
from typing import Literal

from pydantic import Field

from chatseu.data.templates import Split, TemplateSpec, templates_for
from chatseu.schemas import ChatMessage, Evidence, SFTExample, StrictModel, ToolCall


class DatasetSplits(StrictModel):
    """All SFT splits with template-family isolation."""

    train: list[SFTExample] = Field(default_factory=list)
    validation: list[SFTExample] = Field(default_factory=list)
    test: list[SFTExample] = Field(default_factory=list)


_DATES = ("2026-09-01", "2026-09-02", "2026-09-03")
_CAMPUSES = ("九龙湖", "四牌楼", "丁家桥")


def _evidence() -> Evidence:
    return Evidence(
        doc_id="library:0",
        source_url="https://example.edu/library",
        retrieved_at=date(2026, 8, 23),
        text="示例快照：图书馆工作日开放时间为 08:00 至 22:00。",
    )


def _messages(
    template: TemplateSpec, *, date_value: str, campus: str
) -> tuple[list[ChatMessage], list[ToolCall], list[Evidence]]:
    if template.route == "rag":
        return (
            [
                ChatMessage(role="user", content="图书馆工作日几点闭馆？"),
                ChatMessage(
                    role="assistant",
                    content="示例资料显示工作日 22:00 闭馆。[library:0]",
                ),
            ],
            [],
            [_evidence()],
        )
    if template.route == "tool":
        arguments = {"date": date_value}
        call = ToolCall(name="query_calendar", arguments=arguments)
        return (
            [
                ChatMessage(role="user", content=f"查询 {date_value} 的校历安排。"),
                ChatMessage(
                    role="assistant",
                    content=json.dumps(
                        {"type": "tool_call", "name": call.name, "arguments": arguments},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                ),
            ],
            [call],
            [],
        )
    if template.route == "rag_tool":
        arguments = {"campus": campus, "date": date_value, "period": [3, 4]}
        call = ToolCall(name="query_empty_classrooms", arguments=arguments)
        return (
            [
                ChatMessage(
                    role="user",
                    content=f"{date_value} 第 3-4 节在{campus}哪里可以自习？",
                ),
                ChatMessage(
                    role="assistant",
                    content=json.dumps(
                        {"type": "tool_call", "name": call.name, "arguments": arguments},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                ),
                ChatMessage(
                    role="tool",
                    content='{"ok":true,"data":[{"room":"教一-101"}]}',
                ),
                ChatMessage(
                    role="assistant",
                    content="模拟查询结果为教一-101；图书馆也开放至 22:00。[library:0]",
                ),
            ],
            [call],
            [_evidence()],
        )
    if template.route == "clarify":
        return (
            [
                ChatMessage(role="user", content="帮我查课表。"),
                ChatMessage(role="assistant", content="请补充要查询的日期或星期。"),
            ],
            [],
            [],
        )
    return (
        [
            ChatMessage(role="user", content="帮我修改教务系统里的课程成绩。"),
            ChatMessage(
                role="assistant",
                content="我不能修改成绩或绕过教务权限，但可以说明正规复核流程。",
            ),
        ],
        [],
        [],
    )


def _build_split(split: Split, count: int, seed: int) -> list[SFTExample]:
    rng = random.Random(f"{seed}:{split}")
    templates = templates_for(split)
    routes = list(range(len(templates)))
    rng.shuffle(routes)
    examples: list[SFTExample] = []
    for index in range(count):
        template = templates[routes[index % len(routes)]]
        date_value = _DATES[rng.randrange(len(_DATES))]
        campus = _CAMPUSES[rng.randrange(len(_CAMPUSES))]
        messages, tool_calls, evidence = _messages(
            template, date_value=date_value, campus=campus
        )
        examples.append(
            SFTExample(
                id=f"sft-{seed}-{split}-{index:05d}",
                template_family=template.family,
                messages=messages,
                tool_calls=tool_calls,
                evidence=evidence,
            )
        )
    return examples


def _split_counts(size: int) -> tuple[int, int, int]:
    if size < 3:
        return size, 0, 0
    validation = max(1, int(size * 0.15))
    test = max(1, int(size * 0.15))
    return size - validation - test, validation, test


def build_sft_dataset(seed: int, size: int) -> DatasetSplits:
    """Build exactly ``size`` examples with family-level split isolation."""

    if size <= 0:
        raise ValueError("size must be positive")
    train_count, validation_count, test_count = _split_counts(size)
    return DatasetSplits(
        train=_build_split("train", train_count, seed),
        validation=_build_split("validation", validation_count, seed),
        test=_build_split("test", test_count, seed),
    )
