"""Typed configuration loading for ChatSEU-Align."""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict


class ModelConfig(BaseModel):
    """Model settings shared by training and application workflows."""

    model_config = ConfigDict(extra="forbid")

    name: str
    max_seq_length: int
    load_in_4bit: bool


class DataConfig(BaseModel):
    """Dataset locations and deterministic split settings."""

    model_config = ConfigDict(extra="forbid")

    train_path: Path
    validation_path: Path
    seed: int


class AppConfig(BaseModel):
    """Top-level application configuration."""

    model_config = ConfigDict(extra="forbid")

    model: ModelConfig
    data: DataConfig
    output_dir: Path


def load_config(path: Path) -> AppConfig:
    """Load and validate an application configuration from a YAML file."""

    with path.open(encoding="utf-8") as config_file:
        payload: Any = yaml.safe_load(config_file)

    return AppConfig.model_validate(payload)
