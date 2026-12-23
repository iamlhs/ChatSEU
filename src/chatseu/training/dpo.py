"""Preference alignment from an existing SFT QLoRA adapter."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from chatseu.data.io import read_jsonl
from chatseu.schemas import PreferenceExample, StrictModel
from chatseu.training.common import set_python_seed, sha256_file
from chatseu.training.manifest import write_run_manifest


class DPOTrainingConfig(StrictModel):
    """Strict inputs for adapter-aware DPO training."""

    model_name: str = Field(min_length=1)
    dataset_path: Path
    sft_adapter: Path
    output_dir: Path
    max_length: int = Field(gt=0)
    seed: int
    beta: float = Field(gt=0)
    learning_rate: float = Field(gt=0)
    per_device_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    num_train_epochs: float = Field(gt=0)
    logging_steps: int = Field(gt=0)
    label_filter: Literal["human", "rule", "mixed"] = "mixed"
    runtime_protocol_alignment: bool = False
    system_prompt_version: Literal["v1", "route_v2"] = "v1"
    gradient_checkpointing: bool = False

    @model_validator(mode="after")
    def reject_unsafe_checkpoint_recomputation(self) -> DPOTrainingConfig:
        if self.gradient_checkpointing:
            raise ValueError(
                "gradient checkpointing is incompatible with the dual-adapter reference"
            )
        return self


def load_dpo_config(path: Path) -> DPOTrainingConfig:
    with Path(path).open(encoding="utf-8") as handle:
        return DPOTrainingConfig.model_validate(yaml.safe_load(handle))


def format_dpo_example(
    example: PreferenceExample,
    tokenizer: Any | None = None,
    *,
    runtime_protocol_alignment: bool = False,
    tools: list[dict[str, Any]] | None = None,
    system_prompt_version: Literal["v1", "route_v2"] = "v1",
) -> dict[str, Any]:
    """Convert the strict project schema to explicit conversational DPO."""

    if not runtime_protocol_alignment:
        return {
            "prompt": [
                {
                    "role": "system",
                    "content": (
                        "你是校园问答助手。只给出可观察的答案或 JSON 工具调用。"
                    ),
                },
                {"role": "user", "content": example.prompt},
            ],
            "chosen": [{"role": "assistant", "content": example.chosen}],
            "rejected": [{"role": "assistant", "content": example.rejected}],
            "label_source": example.label_source,
        }
    if tokenizer is None or tools is None:
        raise ValueError("runtime protocol alignment requires tokenizer and tools")
    from chatseu.agent.runtime import build_system_message

    messages = [message.model_dump(mode="json") for message in example.prompt_messages]
    if not messages:
        messages = [{"role": "user", "content": example.prompt}]
    messages.insert(
        0,
        {
            "role": "system",
            "content": build_system_message(
                example.evidence, version=system_prompt_version
            ),
        },
    )
    prompt = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
    )
    return {
        "prompt": prompt,
        "chosen": example.chosen,
        "rejected": example.rejected,
        "label_source": example.label_source,
    }


def _filter_examples(
    examples: list[PreferenceExample], label_filter: str
) -> list[PreferenceExample]:
    if label_filter == "mixed":
        return examples
    return [example for example in examples if example.label_source == label_filter]


def _activate_train_adapter(model: Any) -> int:
    """Restore the train adapter after loading a frozen reference adapter."""

    model.set_adapter("default", inference_mode=False)
    model.train()
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable == 0:
        raise RuntimeError("DPO train adapter has no trainable parameters")
    return trainable


def run_dpo(
    cfg: DPOTrainingConfig,
    *,
    sft_adapter: Path | None = None,
    dataset_path: Path | None = None,
    output_dir: Path | None = None,
    max_steps: int = -1,
    dataset_limit: int | None = None,
) -> dict[str, float]:
    """Run DPO against an explicit frozen copy of the source SFT adapter."""

    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        set_seed,
    )
    from trl import DPOConfig, DPOTrainer

    from chatseu.tools.registry import build_default_registry

    set_python_seed(cfg.seed)
    set_seed(cfg.seed)
    adapter = Path(sft_adapter or cfg.sft_adapter)
    source = Path(dataset_path or cfg.dataset_path)
    destination = Path(output_dir or cfg.output_dir)
    examples = _filter_examples(read_jsonl(source, PreferenceExample), cfg.label_filter)
    if dataset_limit is not None:
        if dataset_limit <= 0:
            raise ValueError("dataset_limit must be positive")
        examples = examples[:dataset_limit]
    if len(examples) < 2:
        raise ValueError("DPO requires at least two valid preference pairs")

    tokenizer = AutoTokenizer.from_pretrained(adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=cfg.gradient_checkpointing
    )
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    model.load_adapter(adapter, adapter_name="reference", is_trainable=False)
    trainable_parameters = _activate_train_adapter(model)
    tool_schemas = (
        build_default_registry().schemas() if cfg.runtime_protocol_alignment else None
    )
    args = DPOConfig(
        output_dir=str(destination),
        max_length=cfg.max_length,
        beta=cfg.beta,
        loss_type="sigmoid",
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=max_steps,
        logging_steps=cfg.logging_steps,
        save_strategy="no",
        eval_strategy="no",
        bf16=True,
        gradient_checkpointing=cfg.gradient_checkpointing,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
        model_adapter_name="default",
        ref_adapter_name="reference",
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=args,
        train_dataset=Dataset.from_list(
            [
                format_dpo_example(
                    item,
                    tokenizer=tokenizer,
                    runtime_protocol_alignment=cfg.runtime_protocol_alignment,
                    tools=tool_schemas,
                    system_prompt_version=cfg.system_prompt_version,
                )
                for item in examples
            ]
        ),
        processing_class=tokenizer,
    )
    result = trainer.train()
    train_loss = float(result.metrics.get("train_loss", math.nan))
    if not math.isfinite(train_loss):
        raise RuntimeError(f"non-finite DPO loss: {train_loss}")
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(destination)
    metrics = {
        key: float(value)
        for key, value in result.metrics.items()
        if isinstance(value, (int, float))
    }
    for log in reversed(trainer.state.log_history):
        reward_metrics = {
            key: float(value)
            for key, value in log.items()
            if key.startswith("rewards/") and isinstance(value, (int, float))
        }
        if reward_metrics:
            metrics.update(reward_metrics)
            break
    effective_config = {
        **cfg.model_dump(mode="json"),
        "effective_sft_adapter": str(adapter),
        "effective_dataset_path": str(source),
        "label_counts": {
            label: sum(item.label_source == label for item in examples)
            for label in ("human", "rule")
        },
        "source_adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
        "reference_policy": "frozen_sft_adapter",
        "trainable_parameters": trainable_parameters,
    }
    write_run_manifest(
        destination,
        effective_config,
        [source],
        model_revision=getattr(base.config, "_commit_hash", None),
        metrics=metrics,
    )
    return metrics
