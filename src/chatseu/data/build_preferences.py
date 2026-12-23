"""Build prompts reserved for post-SFT human preference collection."""

from __future__ import annotations

from chatseu.data.build_eval import build_cases_for_purpose
from chatseu.schemas import EvalCase


def build_preference_prompts(seed: int, size: int) -> list[EvalCase]:
    """Return auditable prompts that are disjoint from frozen eval wording."""

    return build_cases_for_purpose(seed, size, "preference")
