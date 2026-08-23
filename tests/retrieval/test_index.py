"""Behavioral tests for citation-preserving local retrieval."""

from __future__ import annotations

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
            text="图书馆开放时间：周一至周五 08:00—22:00，闭馆前请归还图书。",
        ),
        DocumentChunk(
            doc_id="calendar:0",
            source_url="https://example.edu/calendar",
            text="校历显示春季学期从二月开始，考试周安排在六月。",
        ),
    ]


def test_search_returns_stable_source_metadata(sample_chunks: list[DocumentChunk]) -> None:
    """Search results retain the chunk's stable ID, URL, and matching text."""

    hits = LocalRetriever(sample_chunks).search("图书馆几点闭馆?", k=2)

    assert hits[0].doc_id.startswith("library:")
    assert hits[0].source_url == "https://example.edu/library"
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
        "    path: library.md\n",
        encoding="utf-8",
    )

    chunks = load_documents(manifest)

    assert [chunk.doc_id for chunk in chunks] == ["library:0", "library:1"]
    assert all(chunk.source_url == "https://example.edu/library" for chunk in chunks)
    assert "闭馆" in chunks[1].text

