"""Behavioral tests for citation-preserving local retrieval."""

from __future__ import annotations

from datetime import date
import os

import pytest

from chatseu.retrieval.documents import DocumentChunk, load_documents
from chatseu.retrieval.index import LocalRetriever


@pytest.fixture
def sample_chunks() -> list[DocumentChunk]:
    """Provide deterministic fixture chunks with verifiable source metadata."""

    return [
        DocumentChunk(
            doc_id="library:0",
            source_url="https://example.edu/library",
            retrieved_at=date(2026, 8, 23),
            text="图书馆开放时间：周一至周五 08:00—22:00，闭馆前请归还图书。",
        ),
        DocumentChunk(
            doc_id="calendar:0",
            source_url="https://example.edu/calendar",
            retrieved_at=date(2026, 8, 23),
            text="校历显示春季学期从二月开始，考试周安排在六月。",
        ),
    ]


def test_search_returns_stable_source_metadata(sample_chunks: list[DocumentChunk]) -> None:
    """Search results retain the chunk's stable ID, URL, and matching text."""

    hits = LocalRetriever(sample_chunks).search("图书馆几点闭馆?", k=2)

    assert hits[0].doc_id.startswith("library:")
    assert hits[0].source_url == "https://example.edu/library"
    assert hits[0].retrieved_at == date(2026, 8, 23)
    assert "闭馆" in hits[0].text


def test_repeated_searches_have_identical_order(sample_chunks: list[DocumentChunk]) -> None:
    """Ranking is deterministic, including when scores tie."""

    retriever = LocalRetriever(sample_chunks)

    first = retriever.search("学期", k=2)
    second = retriever.search("学期", k=2)

    assert first == second


def test_load_documents_splits_markdown_and_derives_ids(tmp_path) -> None:
    """Manifest loading resolves local files and gives chunks stable source IDs."""

    source = tmp_path / "library.md"
    source.write_text(
        "# 图书馆\n\n开放时间：周一至周五。\n\n"
        "## 闭馆\n\n每日 22:00 闭馆。\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "sources:\n"
        "  - key: library\n"
        "    url: https://example.edu/library\n"
        "    retrieved_at: '2026-08-23'\n"
        "    path: library.md\n",
        encoding="utf-8",
    )

    chunks = load_documents(manifest)

    assert [chunk.doc_id for chunk in chunks] == ["library:0", "library:1"]
    assert all(chunk.source_url == "https://example.edu/library" for chunk in chunks)
    assert all(chunk.retrieved_at == date(2026, 8, 23) for chunk in chunks)
    assert "闭馆" in chunks[1].text


def test_load_documents_rejects_parent_directory_escape(tmp_path) -> None:
    """A source path must not read a file above the manifest directory."""

    outside = tmp_path.parent / "outside.md"
    outside.write_text("# outside\nsecret", encoding="utf-8")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "sources:\n"
        "  - key: escape\n"
        "    url: https://example.edu/escape\n"
        "    retrieved_at: '2026-08-23'\n"
        "    path: ../outside.md\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="within manifest directory"):
        load_documents(manifest)


def test_load_documents_rejects_absolute_path(tmp_path) -> None:
    """A source path must be manifest-relative, even when its file exists."""

    absolute_source = tmp_path / "absolute.md"
    absolute_source.write_text("# absolute\ncontent", encoding="utf-8")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "sources:\n"
        "  - key: absolute\n"
        "    url: https://example.edu/absolute\n"
        "    retrieved_at: '2026-08-23'\n"
        f"    path: {absolute_source.as_posix()}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="relative"):
        load_documents(manifest)


def test_load_documents_rejects_non_iso_retrieved_at(tmp_path) -> None:
    """Manifest provenance dates must use the strict ISO calendar form."""

    source = tmp_path / "source.md"
    source.write_text("# source\ncontent", encoding="utf-8")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "sources:\n"
        "  - key: source\n"
        "    url: https://example.edu/source\n"
        "    retrieved_at: '2026-8-23'\n"
        "    path: source.md\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        load_documents(manifest)


def test_load_documents_rejects_symlink_escape(tmp_path) -> None:
    """A symlink inside the manifest directory must not expose outside files."""

    outside = tmp_path.parent / "symlink-outside.md"
    outside.write_text("# outside\nsecret", encoding="utf-8")
    linked = tmp_path / "linked.md"
    try:
        os.symlink(outside, linked)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable in this environment")

    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "sources:\n"
        "  - key: symlink\n"
        "    url: https://example.edu/symlink\n"
        "    retrieved_at: '2026-08-23'\n"
        "    path: linked.md\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="within manifest directory"):
        load_documents(manifest)
