"""Deterministic synthetic campus-tool interfaces."""

from chatseu.tools.models import ToolResult, ToolSpec
from chatseu.tools.registry import ToolRegistry, build_default_registry

__all__ = ["ToolRegistry", "ToolResult", "ToolSpec", "build_default_registry"]
