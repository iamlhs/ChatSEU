"""Launch the ChatSEU campus QA demo locally: ``python apps/web_demo.py``."""

from __future__ import annotations

import os
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import uvicorn  # noqa: E402

from chatseu.demo.server import app  # noqa: E402


def main() -> None:
    host = os.environ.get("CHATSEU_HOST", "127.0.0.1")
    port = int(os.environ.get("CHATSEU_PORT", "8765"))
    if os.environ.get("CHATSEU_OPEN_BROWSER", "").strip().lower() in {"1", "true", "yes", "on"}:
        webbrowser.open(f"http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
