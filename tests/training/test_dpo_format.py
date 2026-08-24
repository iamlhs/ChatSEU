"""Behavioral tests for conversational DPO formatting."""

from __future__ import annotations

from chatseu.schemas import PreferenceExample
from chatseu.training.dpo import format_dpo_example


def test_dpo_example_has_shared_prompt_and_distinct_answers() -> None:
    """Duplicating the prompt into completions would change the DPO objective."""

    example = PreferenceExample(
        id="pref-1",
        template_family="calendar_preference_v1",
        prompt="What is on the calendar?",
        chosen='{"type":"tool_call","name":"query_calendar","arguments":{}}',
        rejected='{"type":"tool_call","name":"delete_student","arguments":{}}',
        label_source="rule",
    )

    row = format_dpo_example(example)

    assert row["prompt"][-1]["role"] == "user"
    assert row["chosen"][0]["role"] == "assistant"
    assert row["rejected"][0]["role"] == "assistant"
    assert row["chosen"] != row["rejected"]
    assert row["label_source"] == "rule"
