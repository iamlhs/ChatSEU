"""QLoRA supervised fine-tuning with observable assistant-only targets."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field

from chatseu.data.io import read_jsonl
from chatseu.schemas import SFTExample, StrictModel
from chatseu.training.common import set_python_seed
from chatseu.training.manifest import write_run_manifest


class SFTTrainingConfig(StrictModel):
    """Versioned inputs for a single QLoRA SFT run."""

    model_name: str = Field(min_length=1)
    train_path: Path
    validation_path: Path
    output_dir: Path
    max_seq_length: int = Field(gt=0)
    seed: int
    load_in_4bit: bool = True
    learning_rate: float = Field(gt=0)
    per_device_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    num_train_epochs: float = Field(gt=0)
    logging_steps: int = Field(gt=0)
    lora_r: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)
    lora_dropout: float = Field(ge=0, lt=1)
    runtime_protocol_alignment: bool = False
    system_prompt_version: Literal["v1", "route_v2"] = "v1"


def load_sft_config(path: Path) -> SFTTrainingConfig:
    """Load a strict YAML training configuration."""

    with Path(path).open(encoding="utf-8") as handle:
        return SFTTrainingConfig.model_validate(yaml.safe_load(handle))


def _coerce_input_ids(value: Any) -> list[int]:
    """Normalize tokenizer list, tensor, or BatchEncoding outputs."""

    if isinstance(value, Mapping):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return list(value)


def format_sft_example(
    example: SFTExample,
    tokenizer: Any,
    *,
    max_seq_length: int = 2048,
    runtime_protocol_alignment: bool = False,
    tools: list[dict[str, Any]] | None = None,
    system_prompt_version: Literal["v1", "route_v2"] = "v1",
) -> dict[str, list[int]]:
    """Tokenize a conversation and label only assistant message spans."""

    if max_seq_length <= 0:
        raise ValueError("max_seq_length must be positive")
    messages = [message.model_dump(mode="json") for message in example.messages]
    template_kwargs: dict[str, Any] = {}
    if runtime_protocol_alignment:
        if tools is None:
            raise ValueError("runtime protocol alignment requires tool schemas")
        from chatseu.agent.runtime import build_system_message

        messages.insert(
            0,
            {
                "role": "system",
                "content": build_system_message(
                    example.evidence, version=system_prompt_version
                ),
            },
        )
        template_kwargs["tools"] = tools
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        **template_kwargs,
    )
    input_ids = _coerce_input_ids(input_ids)
    labels = [-100] * len(input_ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        before = (
            tokenizer.apply_chat_template(
                messages[:index],
                tokenize=True,
                add_generation_prompt=False,
                **template_kwargs,
            )
            if index
            else []
        )
        through = tokenizer.apply_chat_template(
            messages[: index + 1],
            tokenize=True,
            add_generation_prompt=False,
            **template_kwargs,
        )
        before = _coerce_input_ids(before)
        through = _coerce_input_ids(through)
        start = len(before)
        stop = min(len(through), len(labels))
        labels[start:stop] = input_ids[start:stop]
    input_ids = input_ids[:max_seq_length]
    labels = labels[:max_seq_length]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def build_lora_config(cfg: SFTTrainingConfig):
    """Create the explicit Qwen projection LoRA configuration."""

    from peft import LoraConfig

    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def build_tokenized_rows(
    examples: list[SFTExample],
    tokenizer: Any,
    *,
    max_seq_length: int,
    runtime_protocol_alignment: bool = False,
    tools: list[dict[str, Any]] | None = None,
    system_prompt_version: Literal["v1", "route_v2"] = "v1",
) -> list[dict[str, list[int]]]:
    """Precompute labels to avoid chat templates without generation markers."""

    return [
        format_sft_example(
            item,
            tokenizer,
            max_seq_length=max_seq_length,
            runtime_protocol_alignment=runtime_protocol_alignment,
            tools=tools,
            system_prompt_version=system_prompt_version,
        )
        for item in examples
    ]


def run_sft(
    cfg: SFTTrainingConfig,
    *,
    max_steps: int = -1,
    dataset_limit: int | None = None,
    output_dir: Path | None = None,
) -> dict[str, float]:
    """Train and save only the LoRA adapter, tokenizer, and run manifest."""

    import torch
    from datasets import Dataset
    from peft import prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        set_seed,
    )
    from trl import SFTConfig, SFTTrainer

    from chatseu.tools.registry import build_default_registry

    set_python_seed(cfg.seed)
    set_seed(cfg.seed)
    destination = Path(output_dir or cfg.output_dir)
    train_examples = read_jsonl(cfg.train_path, SFTExample)
    validation_examples = read_jsonl(cfg.validation_path, SFTExample)
    if dataset_limit is not None:
        if dataset_limit <= 0:
            raise ValueError("dataset_limit must be positive")
        train_examples = train_examples[:dataset_limit]
        validation_examples = validation_examples[: max(1, dataset_limit // 4)]
    if not train_examples:
        raise ValueError("training dataset is empty")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=quantization_config,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )
    tool_schemas = (
        build_default_registry().schemas() if cfg.runtime_protocol_alignment else None
    )
    training_args = SFTConfig(
        output_dir=str(destination),
        max_length=cfg.max_seq_length,
        # Labels are precomputed by ``format_sft_example`` because the model's
        # upstream template has no Jinja generation markers for TRL to inspect.
        assistant_only_loss=False,
        packing=False,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=max_steps,
        logging_steps=cfg.logging_steps,
        save_strategy="no",
        eval_strategy="no" if max_steps > 0 else "epoch",
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(
            build_tokenized_rows(
                train_examples,
                tokenizer,
                max_seq_length=cfg.max_seq_length,
                runtime_protocol_alignment=cfg.runtime_protocol_alignment,
                tools=tool_schemas,
                system_prompt_version=cfg.system_prompt_version,
            )
        ),
        eval_dataset=Dataset.from_list(
            build_tokenized_rows(
                validation_examples,
                tokenizer,
                max_seq_length=cfg.max_seq_length,
                runtime_protocol_alignment=cfg.runtime_protocol_alignment,
                tools=tool_schemas,
                system_prompt_version=cfg.system_prompt_version,
            )
        ),
        processing_class=tokenizer,
        peft_config=build_lora_config(cfg),
    )
    result = trainer.train()
    train_loss = float(result.metrics.get("train_loss", math.nan))
    if not math.isfinite(train_loss):
        raise RuntimeError(f"non-finite SFT loss: {train_loss}")
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(destination)
    metrics = {key: float(value) for key, value in result.metrics.items() if isinstance(value, (int, float))}
    revision = getattr(model.config, "_commit_hash", None)
    write_run_manifest(
        destination,
        cfg,
        [cfg.train_path, cfg.validation_path],
        model_revision=revision,
        metrics=metrics,
    )
    return metrics
