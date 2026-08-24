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


ROUTES: tuple[Route, ...] = ("rag", "tool", "rag_tool", "clarify", "refuse")
TEMPLATES: tuple[TemplateSpec, ...] = tuple(
    TemplateSpec(family=f"{route}_{split}_v1", route=route, split=split)
    for split in ("train", "validation", "test")
    for route in ROUTES
)


def templates_for(split: Split) -> tuple[TemplateSpec, ...]:
    """Return the stable route order for one split."""

    return tuple(template for template in TEMPLATES if template.split == split)
