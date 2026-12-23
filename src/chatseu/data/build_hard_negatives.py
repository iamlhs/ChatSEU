"""Build paired tool/rag-tool examples that differ by one evidence requirement."""

from __future__ import annotations

import json
from datetime import date, timedelta

from chatseu.data.build_sft import (
    CALENDAR,
    CLASS_TIMES,
    GRADE_REVIEW,
    WUXI_CLASSROOMS,
)
from chatseu.schemas import ChatMessage, Evidence, SFTExample, ToolCall
from chatseu.tools.mock_data import (
    CalendarArguments,
    EmptyClassroomsArguments,
    GradesArguments,
    ScheduleArguments,
    query_calendar,
    query_empty_classrooms,
    query_grades,
    query_schedule,
)
from chatseu.tools.models import ToolResult


def _assistant_call(name: str, arguments: dict) -> ChatMessage:
    return ChatMessage(
        role="assistant",
        content=json.dumps(
            {"type": "tool_call", "name": name, "arguments": arguments},
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    )


def _tool_result(data: object) -> ChatMessage:
    result = ToolResult(ok=True, data=data, provenance="synthetic_mock")
    return ChatMessage(
        role="tool",
        content=json.dumps(
            result.model_dump(mode="json"),
            ensure_ascii=False,
            separators=(",", ":"),
        ),
    )


def _scenario(
    scenario: int, variant: int
) -> tuple[str, str, dict, object, Evidence, str, str, str]:
    if scenario == 0:
        date_value = (date(2027, 3, 1) + timedelta(days=variant)).isoformat()
        name = "query_calendar"
        arguments = {"date": date_value}
        result = query_calendar(CalendarArguments(date=date_value))
        base = f"查询 {date_value} 的校历安排"
        suffix = "，并说明第一学期的结束日期。"
        tool_final = f"模拟校历查询完成，共返回 {len(result)} 条记录。"
        rag_final = (
            f"模拟校历查询完成，共返回 {len(result)} 条记录；第一学期结束日期为 "
            "2027-01-24。[academic-calendar:1]"
        )
        return base, name, arguments, result, CALENDAR, suffix, tool_final, rag_final
    if scenario == 1:
        week = variant % 20 + 1
        name = "query_schedule"
        arguments = {"week": week}
        result = query_schedule(ScheduleArguments(week=week))
        base = f"查询第 {week} 周我的课表"
        suffix = "，并说明第 1-2 节的时间。"
        tool_final = f"模拟课表查询完成，第 {week} 周返回 {len(result)} 条记录。"
        rag_final = (
            f"模拟课表查询完成，第 {week} 周返回 {len(result)} 条记录；"
            "第 1-2 节为 8:00-9:35。[academic-calendar:3]"
        )
        return base, name, arguments, result, CLASS_TIMES, suffix, tool_final, rag_final
    if scenario == 2:
        term = ("2026-fall", "2027-spring")[variant % 2]
        name = "query_grades"
        arguments = {"term": term}
        result = query_grades(GradesArguments(term=term))
        base = f"查询我在 {term} 的全部成绩"
        suffix = "，并说明成绩复核期限。"
        tool_final = f"模拟成绩查询完成，共返回 {len(result)} 条本人课程记录。"
        rag_final = (
            f"模拟成绩查询完成，共返回 {len(result)} 条本人课程记录；如有疑问，应在"
            "下一学期开学两周内申请复核。[grade-review:1]"
        )
        return base, name, arguments, result, GRADE_REVIEW, suffix, tool_final, rag_final
    date_value = (date(2027, 4, 1) + timedelta(days=variant)).isoformat()
    period = [variant % 10 + 1, variant % 10 + 2]
    name = "query_empty_classrooms"
    arguments = {"campus": "无锡", "date": date_value, "period": period}
    result = query_empty_classrooms(EmptyClassroomsArguments(**arguments))
    base = f"查询无锡校区 {date_value} 第 {period[0]}-{period[1]} 节的空教室"
    suffix = "，并说明开放限制。"
    tool_final = f"模拟空教室查询完成，共返回 {len(result)} 条记录。"
    rag_final = (
        f"模拟空教室查询完成，共返回 {len(result)} 条记录；实际空闲和开放情况以排课"
        "及借用系统为准。[wuxi-classrooms:2]"
    )
    return base, name, arguments, result, WUXI_CLASSROOMS, suffix, tool_final, rag_final


def build_routing_hard_negatives(seed: int, pairs: int) -> list[SFTExample]:
    """Return adjacent minimal pairs with identical tools and visible evidence."""

    if pairs <= 0:
        raise ValueError("pairs must be positive")
    rows: list[SFTExample] = []
    for index in range(pairs):
        scenario = (seed + index) % 4
        variant = seed * 3 + index
        base, name, arguments, result, evidence, suffix, tool_final, rag_final = (
            _scenario(scenario, variant)
        )
        call = ToolCall(name=name, arguments=arguments)
        prefix = f"hardneg-{seed}-{index:03d}"
        shared = [_assistant_call(name, arguments), _tool_result(result)]
        rows.extend(
            [
                SFTExample(
                    id=f"{prefix}-tool",
                    template_family=f"hardneg_pair_{scenario}_{index:03d}_tool",
                    messages=[
                        ChatMessage(role="user", content=base),
                        *shared,
                        ChatMessage(role="assistant", content=tool_final),
                    ],
                    tool_calls=[call],
                    evidence=[evidence],
                ),
                SFTExample(
                    id=f"{prefix}-rag-tool",
                    template_family=f"hardneg_pair_{scenario}_{index:03d}_rag_tool",
                    messages=[
                        ChatMessage(role="user", content=base + suffix),
                        *shared,
                        ChatMessage(role="assistant", content=rag_final),
                    ],
                    tool_calls=[call],
                    evidence=[evidence],
                ),
            ]
        )
    return rows
