"""Behavioral tests for auditable human preference collection."""

from __future__ import annotations

import json

import pytest

from chatseu.data.preferences import (
    Annotation,
    Candidate,
    CandidatePair,
    export_dpo,
    export_rows,
    randomize_pair,
    record_annotation,
)


def make_pair() -> CandidatePair:
    return CandidatePair(
        id="pair-1",
        template_family="calendar_preference_v1",
        prompt="What is on the calendar?",
        candidate_a=Candidate(
            id="candidate-a",
            text="Bad answer",
            seed=11,
            temperature=0.7,
            top_p=0.9,
        ),
        candidate_b=Candidate(
            id="candidate-b",
            text="Good answer",
            seed=29,
            temperature=0.9,
            top_p=0.95,
        ),
    )


def test_export_restores_chosen_rejected_after_random_display() -> None:
    """Losing display identity would invert human choices in the DPO export."""

    displayed = randomize_pair(make_pair(), seed=42)
    annotation = Annotation.from_display(
        displayed,
        selection="left" if displayed.left.id == "candidate-b" else "right",
        reason_tags=["grounded"],
    )

    output = export_rows([annotation])

    assert output[0].chosen == "Good answer"
    assert output[0].rejected == "Bad answer"
    assert output[0].label_source == "human"


def test_both_bad_requires_a_reason_and_is_not_exported() -> None:
    """Unexplained both-bad labels are not actionable training feedback."""

    displayed = randomize_pair(make_pair(), seed=7)
    with pytest.raises(ValueError, match="reason"):
        Annotation.from_display(displayed, selection="both_bad", reason_tags=[])

    annotation = Annotation.from_display(
        displayed, selection="both_bad", reason_tags=["both_hallucinate"]
    )
    assert export_rows([annotation]) == []


def test_record_is_append_only_and_export_preserves_audit_fields(tmp_path) -> None:
    """Overwriting prior labels would destroy the human audit trail."""

    pair = make_pair()
    displayed = randomize_pair(pair, seed=42)
    first = Annotation.from_display(
        displayed, selection="left", reason_tags=["clearer"]
    )
    second = Annotation.from_display(
        displayed, selection="right", reason_tags=["more_precise"]
    )
    source = tmp_path / "annotations.jsonl"
    record_annotation(source, first)
    record_annotation(source, second)

    assert len(source.read_text(encoding="utf-8").splitlines()) == 2
    output = tmp_path / "dpo.jsonl"
    count = export_dpo(source, output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert count == 2
    assert rows[0]["label_source"] == "human"
    assert rows[0]["id"].startswith("pair-1:")
