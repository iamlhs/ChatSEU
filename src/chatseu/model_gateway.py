"""Model gateway protocol and lazy Transformers implementation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Protocol

_QWEN_TOOL_CALL = re.compile(r"\A<tool_call>\s*(\{.*\})\s*</tool_call>\Z", re.DOTALL)


def normalize_model_output(text: str) -> str:
    """Map one exact Qwen-native tool wrapper to the Agent action contract."""

    stripped = text.strip()
    match = _QWEN_TOOL_CALL.fullmatch(stripped)
    if match is None:
        return stripped
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return stripped
    if (
        not isinstance(payload, dict)
        or set(payload) != {"name", "arguments"}
        or not isinstance(payload.get("name"), str)
        or not isinstance(payload.get("arguments"), dict)
    ):
        return stripped
    return json.dumps(
        {"type": "tool_call", **payload},
        ensure_ascii=False,
        separators=(",", ":"),
    )


class ChatModel(Protocol):
    """Minimal generation boundary consumed by the Agent runtime."""

    def generate(self, messages: list[dict[str, str]], tools: list[dict]) -> str:
        """Generate one observable answer or structured tool action."""


class TransformersGateway:
    """Lazy-load a Hugging Face causal language model on first generation."""

    def __init__(
        self,
        model_name: str,
        *,
        adapter_path: Path | None = None,
        load_in_4bit: bool = False,
        max_new_tokens: int = 512,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.adapter_path = Path(adapter_path) if adapter_path is not None else None
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.model_kwargs = dict(model_kwargs or {})
        self._model: Any | None = None
        self._tokenizer: Any | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs = {"device_map": "auto", **self.model_kwargs}
        if self.load_in_4bit:
            import torch
            from transformers import BitsAndBytesConfig

            kwargs.setdefault("dtype", torch.bfloat16)
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        tokenizer_source = self.adapter_path or self.model_name
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        base = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        if self.adapter_path is None:
            self._model = base
        else:
            from peft import PeftModel

            self._model = PeftModel.from_pretrained(base, self.adapter_path)
        self._model.eval()

    def generate(self, messages: list[dict[str, str]], tools: list[dict]) -> str:
        self._load()
        assert self._model is not None and self._tokenizer is not None
        inputs = self._tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self._model.device)
        output = self._model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        generated = output[0, inputs["input_ids"].shape[1] :]
        decoded = self._tokenizer.decode(generated, skip_special_tokens=True)
        return normalize_model_output(decoded)
