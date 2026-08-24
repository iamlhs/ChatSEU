"""Write an auditable manifest next to every adapter checkpoint."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from pydantic import BaseModel

from chatseu.training.common import sha256_file


_PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "bitsandbytes",
    "datasets",
    "accelerate",
)


def _versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in _PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def torch_gpu_information(
    torch_module: Any, *, visible_devices: str | None
) -> list[dict[str, str]]:
    """Read fast, process-relevant GPU properties from PyTorch."""

    if not torch_module.cuda.is_available():
        return []
    physical_indices = (
        [value.strip() for value in visible_devices.split(",")]
        if visible_devices
        else []
    )
    records: list[dict[str, str]] = []
    for logical_index in range(torch_module.cuda.device_count()):
        properties = torch_module.cuda.get_device_properties(logical_index)
        physical_index = (
            physical_indices[logical_index]
            if logical_index < len(physical_indices)
            else str(logical_index)
        )
        records.append(
            {
                "logical_index": str(logical_index),
                "physical_index": physical_index,
                "name": properties.name,
                "memory_mib": str(properties.total_memory // (1024 * 1024)),
                "compute_capability": f"{properties.major}.{properties.minor}",
            }
        )
    return records


def _gpu_information() -> list[dict[str, str]]:
    try:
        import torch

        records = torch_gpu_information(
            torch, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES")
        )
        if records:
            return records
    except (ImportError, RuntimeError):
        pass
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return []
    records = []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",", maxsplit=3)]
        if len(fields) == 4:
            records.append(dict(zip(("index", "name", "uuid", "memory_mib"), fields)))
    return records


def write_run_manifest(
    output_dir: Path,
    cfg: BaseModel | Mapping[str, Any],
    data_paths: list[Path],
    *,
    model_revision: str | None = None,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Record the exact software, hardware, data, and configuration used."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_payload = cfg.model_dump(mode="json") if isinstance(cfg, BaseModel) else dict(cfg)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": _versions(),
        "gpus": _gpu_information(),
        "model_revision": model_revision,
        "config": config_payload,
        "data_sha256": {str(path): sha256_file(path) for path in data_paths},
        "metrics": dict(metrics or {}),
    }
    path = output_dir / "run_manifest.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path
