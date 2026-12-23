"""Behavioral tests for conversational DPO formatting."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from chatseu.schemas import ChatMessage, Evidence, PreferenceExample
from chatseu.training.dpo import (
    DPOTrainingConfig,
    _activate_train_adapter,
    format_dpo_example,
)


class RecordingTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        tools: list[dict] | None = None,
    ) -> str:
        self.calls.append({"messages": messages, "tools": tools})
        assert tokenize is False
        assert add_generation_prompt is True
        return "RENDERED_PROMPT"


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


def test_runtime_aligned_dpo_preserves_tool_context_and_frozen_prompt() -> None:
    example = PreferenceExample(
        id="pref-tool-final",
        template_family="hardneg_pair_tool",
        prompt="查询我的课表",
        prompt_messages=[
            ChatMessage(role="user", content="查询我的课表"),
            ChatMessage(role="assistant", content='{"type":"tool_call"}'),
            ChatMessage(role="tool", content='{"ok":true}'),
        ],
        evidence=[
            Evidence(
                doc_id="calendar:1",
                source_url="https://example.edu/calendar",
                retrieved_at=date(2026, 8, 27),
                text="第一学期结束日期为 2027-01-24。",
            )
        ],
        chosen="查询完成。",
        rejected="查询完成。[calendar:1]",
        label_source="rule",
    )
    tokenizer = RecordingTokenizer()
    tools = [{"type": "function", "function": {"name": "query_schedule"}}]

    row = format_dpo_example(
        example,
        tokenizer=tokenizer,
        runtime_protocol_alignment=True,
        tools=tools,
        system_prompt_version="route_v2",
    )

    assert row["prompt"] == "RENDERED_PROMPT"
    assert row["chosen"] == "查询完成。"
    assert row["rejected"] == "查询完成。[calendar:1]"
    assert tokenizer.calls[0]["tools"] == tools
    messages = tokenizer.calls[0]["messages"]
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert "do not cite retrieved evidence" in messages[0]["content"]
    assert "calendar:1" in messages[0]["content"]


def test_dual_adapter_dpo_rejects_gradient_checkpointing() -> None:
    kwargs = {
        "model_name": "model",
        "dataset_path": Path("preferences.jsonl"),
        "sft_adapter": Path("adapter"),
        "output_dir": Path("output"),
        "max_length": 2048,
        "seed": 42,
        "beta": 0.1,
        "learning_rate": 5e-6,
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "num_train_epochs": 1.0,
        "logging_steps": 1,
        "gradient_checkpointing": True,
    }

    with pytest.raises(ValueError, match="dual-adapter reference"):
        DPOTrainingConfig(**kwargs)


def test_reference_load_is_followed_by_explicit_train_adapter_activation() -> None:
    class FakeParameter:
        requires_grad = True
        _size = 7

        def numel(self) -> int:
            return self._size

    class FakeModel:
        active_adapter = "reference"

        def __init__(self) -> None:
            self.training = False

        def set_adapter(self, name: str, *, inference_mode: bool) -> None:
            assert inference_mode is False
            self.active_adapter = name

        def train(self) -> None:
            self.training = True

        def parameters(self):
            return iter([FakeParameter()])

    model = FakeModel()

    trainable = _activate_train_adapter(model)

    assert model.active_adapter == "default"
    assert model.training is True
    assert trainable == 7
