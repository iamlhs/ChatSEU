"""Small verifiable-reward GRPO experiment on a trainable QLoRA adapter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

from chatseu.data.io import read_jsonl
from chatseu.schemas import PreferenceExample, StrictModel
from chatseu.training.common import set_python_seed, sha256_file
from chatseu.training.manifest import write_run_manifest
from chatseu.training.rewards import (
    answer_reward,
    argument_reward,
    json_reward,
    tool_name_reward,
)

SYSTEM_PROMPT = (
    "你是校园问答助手。需要外部信息时，只输出一个 JSON 工具调用，"
    "字段必须为 type、name、arguments，不得编造工具执行结果。"
)


class GRPOTrainingConfig(StrictModel):
    """Strict inputs for the bounded GRPO experiment."""

    model_name: str = Field(min_length=1)
    dataset_path: Path
    source_adapter: Path
    output_dir: Path
    max_completion_length: int = Field(gt=0)
    seed: int
    beta: float = Field(ge=0)
    temperature: float = Field(gt=0)
    learning_rate: float = Field(gt=0)
    per_device_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    num_generations: int = Field(ge=2)
    num_train_epochs: float = Field(gt=0)
    logging_steps: int = Field(gt=0)


def load_grpo_config(path: Path) -> GRPOTrainingConfig:
    with Path(path).open(encoding="utf-8") as handle:
        return GRPOTrainingConfig.model_validate(yaml.safe_load(handle))


def format_grpo_example(example: PreferenceExample) -> dict[str, Any]:
    """Derive a prompt and verifiable target without exposing the chosen text."""

    try:
        chosen = json.loads(example.chosen)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{example.id}: chosen response is not a verifiable tool call") from exc
    if (
        not isinstance(chosen, dict)
        or set(chosen) != {"type", "name", "arguments"}
        or chosen.get("type") != "tool_call"
        or not isinstance(chosen.get("name"), str)
        or not isinstance(chosen.get("arguments"), dict)
    ):
        raise ValueError(f"{example.id}: chosen response is not a verifiable tool call")
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example.prompt},
        ],
        "expected": {
            "name": chosen["name"],
            "arguments": chosen["arguments"],
        },
    }


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict) and isinstance(last.get("content"), str):
            return last["content"]
    return ""


def _component_rewards(
    completions: list[Any], expected: list[dict[str, Any]], component: Any
) -> list[float]:
    return [
        float(component(_completion_text(completion), target))
        for completion, target in zip(completions, expected, strict=True)
    ]


def json_component_reward(
    completions: list[Any], expected: list[dict[str, Any]], **_: Any
) -> list[float]:
    return _component_rewards(completions, expected, json_reward)


def tool_component_reward(
    completions: list[Any], expected: list[dict[str, Any]], **_: Any
) -> list[float]:
    return _component_rewards(completions, expected, tool_name_reward)


def argument_component_reward(
    completions: list[Any], expected: list[dict[str, Any]], **_: Any
) -> list[float]:
    return _component_rewards(completions, expected, argument_reward)


def answer_component_reward(
    completions: list[Any], expected: list[dict[str, Any]], **_: Any
) -> list[float]:
    return _component_rewards(completions, expected, answer_reward)


def run_grpo(
    cfg: GRPOTrainingConfig,
    *,
    source_adapter: Path | None = None,
    dataset_path: Path | None = None,
    output_dir: Path | None = None,
    max_steps: int = -1,
    dataset_limit: int | None = None,
) -> dict[str, float]:
    """Train one adapter with independently logged, bounded reward components."""

    import torch
    from datasets import Dataset
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        set_seed,
    )
    from trl import GRPOConfig, GRPOTrainer

    set_python_seed(cfg.seed)
    set_seed(cfg.seed)
    adapter = Path(source_adapter or cfg.source_adapter)
    source = Path(dataset_path or cfg.dataset_path)
    destination = Path(output_dir or cfg.output_dir)
    examples = read_jsonl(source, PreferenceExample)
    if dataset_limit is not None:
        if dataset_limit <= 0:
            raise ValueError("dataset_limit must be positive")
        examples = examples[:dataset_limit]
    rows = [format_grpo_example(example) for example in examples]
    if len(rows) < cfg.per_device_batch_size:
        raise ValueError("GRPO dataset is smaller than one training batch")

    tokenizer = AutoTokenizer.from_pretrained(adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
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
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    args = GRPOConfig(
        output_dir=str(destination),
        max_completion_length=cfg.max_completion_length,
        num_generations=cfg.num_generations,
        beta=cfg.beta,
        temperature=cfg.temperature,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=max_steps,
        logging_steps=cfg.logging_steps,
        save_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[
            json_component_reward,
            tool_component_reward,
            argument_component_reward,
            answer_component_reward,
        ],
        args=args,
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
    )
    result = trainer.train()
    train_loss = float(result.metrics.get("train_loss", math.nan))
    if not math.isfinite(train_loss):
        raise RuntimeError(f"non-finite GRPO loss: {train_loss}")
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(destination)
    metrics = {
        key: float(value)
        for log in trainer.state.log_history
        for key, value in log.items()
        if (key.startswith("reward") or key == "kl") and isinstance(value, (int, float))
    }
    metrics["train_loss"] = train_loss
    write_run_manifest(
        destination,
        {
            **cfg.model_dump(mode="json"),
            "effective_source_adapter": str(adapter),
            "effective_dataset_path": str(source),
            "source_adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
        },
        [source],
        model_revision=getattr(base.config, "_commit_hash", None),
        metrics=metrics,
    )
    return metrics
