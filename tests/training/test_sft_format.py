"""Behavioral tests for assistant-only supervised labels."""

from __future__ import annotations

from typing import ClassVar

from chatseu.schemas import ChatMessage, SFTExample
from chatseu.training.sft import build_tokenized_rows, format_sft_example


class FakeTokenizer:
    """Expose stable per-message token spans without external dependencies."""

    role_token: ClassVar[dict[str, int]] = {
        "system": 10,
        "user": 20,
        "assistant": 30,
        "tool": 40,
    }

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> list[int]:
        assert tokenize is True
        assert add_generation_prompt is False
        tokens: list[int] = []
        for message in messages:
            tokens.extend(
                [self.role_token[message["role"]], len(message["content"]) + 100, 2]
            )
        return tokens


class MappingTokenizer(FakeTokenizer):
    """Mirror Transformers versions that return a BatchEncoding-like mapping."""

    def apply_chat_template(self, *args, **kwargs) -> dict[str, list[int]]:
        return {"input_ids": super().apply_chat_template(*args, **kwargs)}


class RuntimeRecordingTokenizer(FakeTokenizer):
    """Record the runtime-only prompt contract supplied to every prefix render."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        tools: list[dict] | None = None,
    ) -> list[int]:
        self.calls.append({"messages": messages, "tools": tools})
        return super().apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
        )


def test_prompt_tokens_are_masked() -> None:
    """Training on the user prompt would teach copying instead of answering."""

    example = SFTExample(
        id="sft-1",
        template_family="calendar_train_v1",
        messages=[
            ChatMessage(role="system", content="Use tools."),
            ChatMessage(role="user", content="What is today?"),
            ChatMessage(role="assistant", content="Today is registration day."),
        ],
    )

    item = format_sft_example(example, FakeTokenizer(), max_seq_length=128)

    first_target = next(i for i, value in enumerate(item["labels"]) if value != -100)
    assert first_target == 6
    assert item["labels"][:first_target] == [-100] * first_target
    assert item["labels"][first_target:] == item["input_ids"][first_target:]


def test_tool_result_tokens_are_masked_between_assistant_turns() -> None:
    """Tool observations are context, not text the model should learn to invent."""

    example = SFTExample(
        id="sft-2",
        template_family="room_train_v1",
        messages=[
            ChatMessage(role="user", content="Find a room."),
            ChatMessage(role="assistant", content='{"type":"tool_call"}'),
            ChatMessage(role="tool", content='{"room":"A101"}'),
            ChatMessage(role="assistant", content="A101 is available."),
        ],
    )

    item = format_sft_example(example, FakeTokenizer(), max_seq_length=128)

    assert item["labels"][0:3] == [-100, -100, -100]
    assert item["labels"][3:6] == item["input_ids"][3:6]
    assert item["labels"][6:9] == [-100, -100, -100]
    assert item["labels"][9:12] == item["input_ids"][9:12]


def test_truncation_keeps_inputs_attention_and_labels_aligned() -> None:
    """Truncating only input IDs would silently corrupt the training batch."""

    example = SFTExample(
        id="sft-3",
        template_family="short_train_v1",
        messages=[
            ChatMessage(role="user", content="Question"),
            ChatMessage(role="assistant", content="Answer"),
        ],
    )

    item = format_sft_example(example, FakeTokenizer(), max_seq_length=4)

    assert len(item["input_ids"]) == 4
    assert len(item["attention_mask"]) == 4
    assert len(item["labels"]) == 4


def test_training_rows_keep_precomputed_assistant_only_labels() -> None:
    """Falling back to raw messages would trigger the unmasked Qwen template path."""

    example = SFTExample(
        id="sft-4",
        template_family="calendar_train_v1",
        messages=[
            ChatMessage(role="user", content="Question"),
            ChatMessage(role="assistant", content="Answer"),
        ],
    )

    rows = build_tokenized_rows([example], FakeTokenizer(), max_seq_length=128)

    assert rows[0]["labels"][:3] == [-100, -100, -100]
    assert rows[0]["labels"][3:] == rows[0]["input_ids"][3:]


def test_batch_encoding_input_ids_are_extracted_before_labeling() -> None:
    """Iterating a BatchEncoding would turn the key name into string tokens."""

    example = SFTExample(
        id="sft-5",
        template_family="mapping_train_v1",
        messages=[
            ChatMessage(role="user", content="Question"),
            ChatMessage(role="assistant", content="Answer"),
        ],
    )

    item = format_sft_example(example, MappingTokenizer(), max_seq_length=128)

    assert item["input_ids"] == [20, 108, 2, 30, 106, 2]
    assert item["labels"] == [-100, -100, -100, 30, 106, 2]


def test_runtime_alignment_injects_agent_system_prompt_and_tool_schemas() -> None:
    example = SFTExample(
        id="sft-runtime",
        template_family="calendar_train_runtime",
        messages=[
            ChatMessage(role="user", content="Check 2026-09-01."),
            ChatMessage(role="assistant", content='{"type":"tool_call"}'),
        ],
    )
    tools = [{"type": "function", "function": {"name": "query_calendar"}}]
    tokenizer = RuntimeRecordingTokenizer()

    item = format_sft_example(
        example,
        tokenizer,
        max_seq_length=128,
        runtime_protocol_alignment=True,
        tools=tools,
    )

    assert tokenizer.calls
    assert all(call["tools"] == tools for call in tokenizer.calls)
    assert all(call["messages"][0]["role"] == "system" for call in tokenizer.calls)
    assert "Never invent tool results" in tokenizer.calls[0]["messages"][0]["content"]
    assert item["labels"][:6] == [-100] * 6
    assert item["labels"][6:] == item["input_ids"][6:]


def test_runtime_alignment_uses_selected_system_prompt_version() -> None:
    example = SFTExample(
        id="sft-route-v2",
        template_family="tool_train_route_v2",
        messages=[
            ChatMessage(role="user", content="Show my 2026-fall grades."),
            ChatMessage(role="assistant", content='{"type":"tool_call"}'),
        ],
    )
    tokenizer = RuntimeRecordingTokenizer()

    format_sft_example(
        example,
        tokenizer,
        runtime_protocol_alignment=True,
        tools=[{"type": "function"}],
        system_prompt_version="route_v2",
    )

    prompt = tokenizer.calls[0]["messages"][0]["content"]
    assert "term alone is sufficient for query_grades" in prompt
    assert "do not cite retrieved evidence" in prompt
