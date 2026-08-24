"""Small dependency-light helpers shared by training stages."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path


def sha256_file(path: Path) -> str:
    """Hash a file in chunks so large training data does not fill memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_python_seed(seed: int) -> None:
    """Seed Python now; Transformers seeds NumPy and Torch during training."""

    random.seed(seed)
