"""Load manifest-described Markdown documents into stable chunks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import yaml


_HEADING = re.compile(r"^#{1,6}(?:[ \t]+|$)")


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A retrievable text chunk with the metadata needed for citation."""

    doc_id: str
    source_url: str
    text: str


def normalize_whitespace(text: str) -> str:
    """Normalize Markdown whitespace without joining separate heading lines."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for line in normalized.split("\n"):
        # U+3000 is common in Chinese web pages; tabs and non-breaking spaces
        # should not create distinct n-grams from ordinary spaces.
        line = re.sub(r"[ \t\u00a0\u3000]+", " ", line).strip()
        lines.append(line)
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _sections(markdown: str) -> list[str]:
    """Split Markdown at headings while retaining each heading as context."""

    sections: list[str] = []
    current: list[str] = []
    for line in markdown.split("\n"):
        if _HEADING.match(line) and current:
            section = normalize_whitespace("\n".join(current))
            if section:
                sections.append(section)
            current = []
        current.append(line)
    section = normalize_whitespace("\n".join(current))
    if section:
        sections.append(section)
    return sections


def split_markdown(markdown: str, *, chunk_size: int = 800, overlap: int = 80) -> list[str]:
    """Split Markdown sections into bounded chunks with deterministic overlap."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks: list[str] = []
    for section in _sections(markdown):
        if len(section) <= chunk_size:
            chunks.append(section)
            continue

        start = 0
        while start < len(section):
            end = min(start + chunk_size, len(section))
            chunk = section[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end == len(section):
                break
            start = end - overlap
    return chunks


def _source_entries(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        entries = payload.get("sources")
    else:
        entries = payload
    if not isinstance(entries, list):
        raise ValueError("manifest must contain a 'sources' list")
    if not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("each manifest source must be a mapping")
    return entries


def load_documents(manifest: Path) -> list[DocumentChunk]:
    """Load and chunk every source in a YAML manifest.

    Source order and chunk order are part of the stable ID contract. Paths are
    resolved relative to the manifest, so the manifest remains portable.
    """

    manifest = Path(manifest)
    with manifest.open(encoding="utf-8") as manifest_file:
        payload = yaml.safe_load(manifest_file)

    chunks: list[DocumentChunk] = []
    seen_keys: set[str] = set()
    for source in _source_entries(payload):
        key = str(source.get("key", "")).strip()
        source_url = str(source.get("source_url", source.get("url", ""))).strip()
        relative_path = source.get("path")
        if not key or not source_url or not isinstance(relative_path, str) or not relative_path.strip():
            raise ValueError("each source requires non-empty key, url, and path")
        if key in seen_keys:
            raise ValueError(f"duplicate source key: {key}")
        seen_keys.add(key)

        source_path = manifest.parent / relative_path
        text = source_path.read_text(encoding="utf-8")
        for chunk_index, chunk_text in enumerate(split_markdown(text)):
            chunks.append(
                DocumentChunk(
                    doc_id=f"{key}:{chunk_index}",
                    source_url=source_url,
                    text=chunk_text,
                )
            )
    return chunks

