"""Tests for the project configuration contract."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chatseu.config import load_config


def test_base_config_has_required_defaults() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")

    assert config.model.name == "Qwen/Qwen3-4B-Instruct-2507"
    assert config.model.max_seq_length == 2048
    assert config.data.seed == 42
