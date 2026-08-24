"""Model gateway protocol and lazy Transformers implementation."""

from __future__ import annotations

from typing import Any, Protocol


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
        max_new_tokens: int = 512,
        model_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.model_kwargs = dict(model_kwargs or {})
        self._model: Any | None = None
        self._tokenizer: Any | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs = {"device_map": "auto", **self.model_kwargs}
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)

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
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()
