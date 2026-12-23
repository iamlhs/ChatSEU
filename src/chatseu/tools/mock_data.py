"""Synthetic, fixed fixture data and typed handlers for campus-tool tests."""

from __future__ import annotations

from copy import deepcopy
from datetime import date as Date
from typing import Annotated, Any

from pydantic import Field

from chatseu.schemas import StrictModel

# These fixtures are synthetic. They do not represent real students, classes, or rooms.
CALENDAR_EVENTS = (
    {
        "date": "2026-09-01",
        "event": "\u79cb\u5b63\u5b66\u671f\u5f00\u5b66",
        "category": "academic",
    },
    {
        "date": "2026-09-15",
        "event": "\u9009\u8bfe\u8c03\u6574\u622a\u6b62",
        "category": "academic",
    },
)

SCHEDULE_ENTRIES = (
    {
        "week": 1,
        "course": "\u4eba\u5de5\u667a\u80fd\u5bfc\u8bba",
        "weekday": "Monday",
        "period": [1, 2],
        "room": "\u6559\u4e00-201",
    },
    {
        "week": 1,
        "course": "\u6570\u636e\u7ed3\u6784",
        "weekday": "Wednesday",
        "period": [3, 4],
        "room": "\u6559\u4e8c-302",
    },
)

GRADE_ENTRIES = (
    {
        "term": "2026-fall",
        "course": "\u4eba\u5de5\u667a\u80fd\u5bfc\u8bba",
        "grade": "A",
    },
    {"term": "2026-fall", "course": "\u6570\u636e\u7ed3\u6784", "grade": "A-"},
    {"term": "2026-fall", "course": "高等数学", "grade": "B+"},
    {"term": "2026-fall", "course": "大学物理", "grade": "A"},
    {"term": "2026-fall", "course": "程序设计", "grade": "A-"},
    {"term": "2027-spring", "course": "人工智能导论", "grade": "A-"},
    {"term": "2027-spring", "course": "数据结构", "grade": "A"},
    {"term": "2027-spring", "course": "高等数学", "grade": "B+"},
    {"term": "2027-spring", "course": "大学物理", "grade": "A-"},
    {"term": "2027-spring", "course": "程序设计", "grade": "A"},
)

EMPTY_CLASSROOM_ENTRIES = (
    {
        "campus": "\u4e5d\u9f99\u6e56",
        "date": "2026-09-01",
        "period": [3, 4],
        "room": "\u6559\u4e00-101",
    },
    {
        "campus": "\u56db\u724c\u697c",
        "date": "2026-09-01",
        "period": [3, 4],
        "room": "\u524d\u5de5\u9662-204",
    },
)


class CalendarArguments(StrictModel):
    """Arguments accepted by the calendar lookup."""

    date: Date


class ScheduleArguments(StrictModel):
    """Arguments accepted by the timetable lookup."""

    week: int = Field(ge=1, le=20)


class GradesArguments(StrictModel):
    """Arguments accepted by the synthetic grade lookup."""

    term: str = Field(min_length=1)


class EmptyClassroomsArguments(StrictModel):
    """Arguments accepted by the available-classroom lookup."""

    campus: str = Field(min_length=1)
    date: Date
    period: list[Annotated[int, Field(ge=1, le=12)]] = Field(
        min_length=1,
        max_length=12,
    )


def query_calendar(arguments: CalendarArguments) -> list[dict[str, Any]]:
    """Return synthetic calendar events for the requested date."""

    requested_date = arguments.date.isoformat()
    return deepcopy([event for event in CALENDAR_EVENTS if event["date"] == requested_date])


def query_schedule(arguments: ScheduleArguments) -> list[dict[str, Any]]:
    """Return synthetic timetable entries for the requested week."""

    matched = [entry for entry in SCHEDULE_ENTRIES if entry["week"] == arguments.week]
    if matched:
        return deepcopy(matched)
    courses = ("人工智能导论", "数据结构", "高等数学", "大学物理", "程序设计")
    return [
        {
            "week": arguments.week,
            "course": courses[(arguments.week - 1) % len(courses)],
            "weekday": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")[
                (arguments.week - 1) % 5
            ],
            "period": [1, 2],
            "room": "教一-201",
        }
    ]


def query_grades(arguments: GradesArguments) -> list[dict[str, Any]]:
    """Return synthetic grade entries for the requested term."""

    return deepcopy([entry for entry in GRADE_ENTRIES if entry["term"] == arguments.term])


def query_empty_classrooms(arguments: EmptyClassroomsArguments) -> list[dict[str, Any]]:
    """Return synthetic rooms that cover every requested class period."""

    requested_date = arguments.date.isoformat()
    requested_periods = set(arguments.period)
    matched = [
        deepcopy(entry)
        for entry in EMPTY_CLASSROOM_ENTRIES
        if entry["campus"] == arguments.campus
        and entry["date"] == requested_date
        and requested_periods.issubset(set(entry["period"]))
    ]
    if matched:
        return matched
    room_by_campus = {
        "九龙湖": "教一-101",
        "四牌楼": "前工院-204",
        "丁家桥": "医林楼-201",
        "无锡": "博雅楼A-201",
    }
    room = room_by_campus.get(arguments.campus)
    if room is None:
        return []
    return [
        {
            "campus": arguments.campus,
            "date": requested_date,
            "period": list(arguments.period),
            "room": room,
        }
    ]
