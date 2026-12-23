"""Deterministic behavior templates shared by training and evaluation data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Route = Literal["rag", "tool", "rag_tool", "clarify", "refuse"]
Split = Literal["train", "validation", "test"]


@dataclass(frozen=True, slots=True)
class TemplateSpec:
    """One behavior family assigned to exactly one dataset split."""

    family: str
    route: Route
    split: Split
    scenario: int
    style: int


ROUTES: tuple[Route, ...] = ("rag", "tool", "rag_tool", "clarify", "refuse")
TEMPLATES: tuple[TemplateSpec, ...] = tuple(
    TemplateSpec(
        family=f"{route.replace('_', '-')}_{split}_s{scenario}_p{style}",
        route=route,
        split=split,
        scenario=scenario,
        style=style,
    )
    for split in ("train", "validation", "test")
    for route in ROUTES
    for scenario in range(4)
    for style in range(3)
)


def templates_for(split: Split, route: Route | None = None) -> tuple[TemplateSpec, ...]:
    """Return the stable route order for one split."""

    return tuple(
        template
        for template in TEMPLATES
        if template.split == split and (route is None or template.route == route)
    )
