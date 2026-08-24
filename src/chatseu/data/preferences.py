"""Auditable candidate randomization, annotation, and DPO export."""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from filelock import FileLock
from pydantic import Field, model_validator

from chatseu.schemas import PreferenceExample, StrictModel


class Candidate(StrictModel):
    """One generated answer with its complete sampling identity."""

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    seed: int
    temperature: float = Field(gt=0)
    top_p: float = Field(gt=0, le=1)


class CandidatePair(StrictModel):
    """Canonical A/B candidates before randomized presentation."""

    id: str = Field(min_length=1)
    template_family: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    candidate_a: Candidate
    candidate_b: Candidate

    @model_validator(mode="after")
    def candidates_must_be_distinct(self) -> "CandidatePair":
        if self.candidate_a.id == self.candidate_b.id:
            raise ValueError("candidate IDs must be distinct")
        if self.candidate_a.text == self.candidate_b.text:
            raise ValueError("candidate texts must be distinct")
        return self


class DisplayPair(StrictModel):
    """A randomized view that retains canonical candidate identity."""

    pair_id: str
    template_family: str
    prompt: str
    left: Candidate
    right: Candidate
    swapped: bool


class Annotation(StrictModel):
    """One append-only human decision over a randomized pair."""

    pair_id: str
    template_family: str
    prompt: str
    left: Candidate
    right: Candidate
    selection: Literal["left", "right", "tie", "both_bad"]
    swapped: bool
    reason_tags: list[str] = Field(default_factory=list)
    annotated_at: str

    @model_validator(mode="after")
    def both_bad_requires_reason(self) -> "Annotation":
        if self.selection == "both_bad" and not self.reason_tags:
            raise ValueError("both_bad selection requires at least one reason tag")
        return self

    @classmethod
    def from_display(
        cls,
        pair: DisplayPair,
        *,
        selection: Literal["left", "right", "tie", "both_bad"],
        reason_tags: list[str],
    ) -> "Annotation":
        return cls(
            pair_id=pair.pair_id,
            template_family=pair.template_family,
            prompt=pair.prompt,
            left=pair.left,
            right=pair.right,
            selection=selection,
            swapped=pair.swapped,
            reason_tags=reason_tags,
            annotated_at=datetime.now(timezone.utc).isoformat(),
        )


def randomize_pair(pair: CandidatePair, seed: int) -> DisplayPair:
    """Randomize display deterministically without losing canonical IDs."""

    swapped = bool(random.Random(f"{seed}:{pair.id}").getrandbits(1))
    left, right = (
        (pair.candidate_b, pair.candidate_a)
        if swapped
        else (pair.candidate_a, pair.candidate_b)
    )
    return DisplayPair(
        pair_id=pair.id,
        template_family=pair.template_family,
        prompt=pair.prompt,
        left=left,
        right=right,
        swapped=swapped,
    )


def record_annotation(path: Path, annotation: Annotation) -> None:
    """Append exactly one complete JSONL row while holding an interprocess lock."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(
        annotation.model_dump(mode="json"), ensure_ascii=False, sort_keys=True
    )
    with FileLock(str(path) + ".lock"):
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def export_rows(annotations: list[Annotation]) -> list[PreferenceExample]:
    """Convert decisive human choices and skip ties or both-bad rows."""

    rows: list[PreferenceExample] = []
    for index, annotation in enumerate(annotations):
        if annotation.selection not in {"left", "right"}:
            continue
        chosen = annotation.left if annotation.selection == "left" else annotation.right
        rejected = annotation.right if annotation.selection == "left" else annotation.left
        rows.append(
            PreferenceExample(
                id=f"{annotation.pair_id}:{index:05d}",
                template_family=annotation.template_family,
                prompt=annotation.prompt,
                chosen=chosen.text,
                rejected=rejected.text,
                label_source="human",
            )
        )
    return rows


def _read_annotations(path: Path) -> list[Annotation]:
    annotations: list[Annotation] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                annotations.append(Annotation.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"invalid annotation row {line_number}: {exc}") from exc
    return annotations


def export_dpo(input_path: Path, output_path: Path) -> int:
    """Atomically export valid preference rows and return the row count."""

    rows = export_rows(_read_annotations(input_path))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    try:
        temporary.write_text(
            "".join(
                json.dumps(row.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
                + "\n"
                for row in rows
            ),
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return len(rows)
