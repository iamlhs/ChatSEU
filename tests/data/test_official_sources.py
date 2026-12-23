"""Contracts for official, auditable Southeast University snapshots."""

from __future__ import annotations

from pathlib import Path

import yaml

from chatseu.retrieval.documents import load_documents


def test_source_manifest_uses_verified_official_pages() -> None:
    manifest = Path("data/sources/manifest.yaml")
    payload = yaml.safe_load(manifest.read_text(encoding="utf-8"))

    assert len(payload["sources"]) >= 4
    assert all(source["verified"] is True for source in payload["sources"])
    assert all(source["status"] == "official_snapshot" for source in payload["sources"])
    assert all("example.edu" not in source["url"] for source in payload["sources"])
    chunks = load_documents(manifest)
    assert len(chunks) >= 12
    assert all("example.edu" not in chunk.source_url for chunk in chunks)
