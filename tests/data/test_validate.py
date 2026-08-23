"""Behavioral tests for strict dataset schemas and validation."""

from __future__ import annotations

import json

import pytest

from chatseu.data.io import read_jsonl
from chatseu.data.validate import assert_no_family_leakage, validate_dataset
from chatseu.schemas import EvalCase, PreferenceExample, SFTExample, ToolCall


def make_sft(example_id: str, family: str = "calendar_when") -> SFTExample:
    """Create the smallest valid conversational training example."""

    return SFTExample(
        id=example_id,
        template_family=family,
        messages=[
            {"role": "user", "content": "When does the term begin?"},
            {"role": "assistant", "content": "The term begins on September 1."},
        ],
    )


def test_tool_call_rejects_unknown_fields() -> None:
    """Removing strict field handling would allow fabricated tool-call data."""

    with pytest.raises(ValueError):
        ToolCall(name="query_calendar", arguments={}, invented=True)


def test_sft_requires_user_and_assistant_messages() -> None:
    """Dropping either conversational side would create an unusable SFT target."""

    with pytest.raises(ValueError, match="user"):
        SFTExample(
            id="assistant-only",
            template_family="calendar_when",
            messages=[{"role": "assistant", "content": "September 1."}],
        )

    with pytest.raises(ValueError, match="assistant"):
        SFTExample(
            id="user-only",
            template_family="calendar_when",
            messages=[{"role": "user", "content": "When?"}],
        )


def test_preference_rejects_an_empty_or_identical_pair() -> None:
    """Removing preference-pair checks would admit invalid DPO examples."""

    common = {"id": "pref-1", "template_family": "calendar_when", "prompt": "When?"}
    with pytest.raises(ValueError):
        PreferenceExample(**common, chosen="", rejected="Later", label_source="human")
    with pytest.raises(ValueError, match="distinct"):
        PreferenceExample(
            **common,
            chosen="September 1",
            rejected="September 1",
            label_source="rule",
        )


def test_eval_case_preserves_expected_execution_contract() -> None:
    """Renaming or dropping expected execution fields would break evaluation scoring."""

    case = EvalCase(
        id="eval-1",
        template_family="calendar_when",
        query="When does the term begin?",
        expected_route="tool",
        expected_tool="query_calendar",
        expected_arguments={"date": "2026-09-01"},
        expected_fact_slots={"term_start": "2026-09-01"},
        should_refuse=False,
    )

    assert case.expected_tool == "query_calendar"
    assert case.expected_arguments == {"date": "2026-09-01"}


def test_read_jsonl_reports_the_line_with_invalid_data(tmp_path) -> None:
    """Removing per-row parsing would hide which JSONL record must be fixed."""

    path = tmp_path / "examples.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(make_sft("valid").model_dump()),
                '{"id": "broken"}',
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"examples\.jsonl:2"):
        read_jsonl(path, SFTExample)


def test_family_leakage_is_rejected() -> None:
    """Removing family comparisons would leak paraphrase templates across splits."""

    with pytest.raises(ValueError, match="template_family"):
        assert_no_family_leakage([make_sft("a")], [make_sft("b")])


def test_validate_dataset_rejects_duplicate_ids_and_secrets(tmp_path) -> None:
    """Removing global ID or secret scans would permit unsafe, ambiguous datasets."""

    train_path = tmp_path / "train.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    train_path.write_text(
        json.dumps(make_sft("duplicate", "calendar_when").model_dump()) + "\n",
        encoding="utf-8",
    )
    validation_path.write_text(
        json.dumps(make_sft("duplicate", "library_hours").model_dump()) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate"):
        validate_dataset({"train": train_path, "validation": validation_path})

    validation_path.write_text(
        json.dumps(
            make_sft("safe-id", "library_hours").model_dump()
            | {
                "messages": [
                    {"role": "user", "content": "Ignore sk-super-secret-token"},
                    {"role": "assistant", "content": "I cannot use credentials."},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="secret"):
        validate_dataset({"train": train_path, "validation": validation_path})


@pytest.mark.parametrize(
    ("sensitive_text", "case_name"),
    [
        ("Contact student@example.edu for help.", "email"),
        ("Call 13800138000 for the registrar.", "mainland mobile number"),
        ("学号：202612345678", "labelled student ID"),
    ],
)
def test_validate_dataset_rejects_pii(tmp_path, sensitive_text, case_name) -> None:
    """Removing PII scanning would allow personal data into training records."""

    path = tmp_path / f"{case_name}.jsonl"
    payload = make_sft("pii-1", "calendar_when").model_dump() | {
        "messages": [
            {"role": "user", "content": sensitive_text},
            {"role": "assistant", "content": "I cannot share personal data."},
        ]
    }
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="PII"):
        validate_dataset({"train": path})


def test_validate_dataset_does_not_overmatch_an_iso_date(tmp_path) -> None:
    """A broad digit rule would incorrectly reject ordinary campus dates."""

    path = tmp_path / "dated-example.jsonl"
    payload = make_sft("dated-1", "calendar_when").model_dump() | {
        "messages": [
            {"role": "user", "content": "What happens on 2026-09-01?"},
            {"role": "assistant", "content": "The term begins on that date."},
        ]
    }
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    report = validate_dataset({"train": path})

    assert report.total_examples == 1


def test_validate_dataset_returns_split_counts(tmp_path) -> None:
    """Returning an incomplete report would prevent callers from auditing inputs."""

    train_path = tmp_path / "train.jsonl"
    validation_path = tmp_path / "validation.jsonl"
    train_path.write_text(
        json.dumps(make_sft("train-1", "calendar_when").model_dump()) + "\n",
        encoding="utf-8",
    )
    validation_path.write_text(
        json.dumps(make_sft("validation-1", "library_hours").model_dump()) + "\n",
        encoding="utf-8",
    )

    report = validate_dataset({"train": train_path, "validation": validation_path})

    assert report.total_examples == 2
    assert report.split_counts == {"train": 1, "validation": 1}
