"""Tests for the model-specific normalization boundary."""

from chatseu.model_gateway import normalize_model_output


def test_normalizes_one_exact_qwen_tool_wrapper() -> None:
    output = normalize_model_output(
        '<tool_call>\n{"name":"query_calendar",'
        '"arguments":{"date":"2026-09-01"}}\n</tool_call>'
    )

    assert output == (
        '{"type":"tool_call","name":"query_calendar",'
        '"arguments":{"date":"2026-09-01"}}'
    )


def test_does_not_normalize_wrapper_with_extra_text_or_fields() -> None:
    extra_text = (
        'Calling now: <tool_call>{"name":"query_calendar",'
        '"arguments":{}}</tool_call>'
    )
    extra_field = (
        '<tool_call>{"name":"query_calendar","arguments":{},'
        '"result":"invented"}</tool_call>'
    )

    assert normalize_model_output(extra_text) == extra_text
    assert normalize_model_output(extra_field) == extra_field
