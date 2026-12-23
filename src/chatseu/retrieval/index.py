"""Deterministic character n-gram TF-IDF retrieval baseline."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from chatseu.schemas import Evidence
from chatseu.retrieval.documents import DocumentChunk, normalize_whitespace


def _terms(text: str) -> list[str]:
    """Return character n-grams suitable for Chinese and mixed text."""

    compact = re.sub(r"\s+", "", normalize_whitespace(text))
    if not compact:
        return []
    return [
        compact[index : index + size]
        for size in (1, 2, 3)
        for index in range(max(0, len(compact) - size + 1))
    ]


class LocalRetriever:
    """Search chunks with a backend-independent, in-memory TF-IDF index."""

    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        self._chunks = tuple(chunks)
        term_counts = [Counter(_terms(chunk.text)) for chunk in self._chunks]
        document_frequency: Counter[str] = Counter()
        for counts in term_counts:
            document_frequency.update(counts.keys())
        document_count = len(self._chunks)
        self._document_frequency = document_frequency
        self._vectors = tuple(
            self._tfidf(counts, document_frequency, document_count) for counts in term_counts
        )

    @staticmethod
    def _tfidf(
        counts: Counter[str], document_frequency: Counter[str], document_count: int
    ) -> dict[str, float]:
        if not counts or not document_count:
            return {}
        total = sum(counts.values())
        return {
            term: (count / total)
            * (math.log((document_count + 1) / (document_frequency[term] + 1)) + 1.0)
            for term, count in counts.items()
        }

    def search(self, query: str, k: int) -> list[Evidence]:
        """Return up to ``k`` evidence records in deterministic score order."""

        return [evidence for evidence, _ in self.search_scored(query, k)]

    def search_scored(self, query: str, k: int) -> list[tuple[Evidence, float]]:
        """Return evidence together with its cosine score for thresholded use."""

        if k <= 0 or not self._chunks or not query.strip():
            return []
        query_vector = self._tfidf(
            Counter(_terms(query)),
            self._document_frequency,
            len(self._chunks),
        )
        query_norm = math.sqrt(sum(value * value for value in query_vector.values()))

        scored: list[tuple[float, int]] = []
        for position, vector in enumerate(self._vectors):
            numerator = sum(query_vector.get(term, 0.0) * value for term, value in vector.items())
            vector_norm = math.sqrt(sum(value * value for value in vector.values()))
            score = numerator / (query_norm * vector_norm) if query_norm and vector_norm else 0.0
            scored.append((score, position))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            (
                Evidence(
                    doc_id=self._chunks[position].doc_id,
                    source_url=self._chunks[position].source_url,
                    retrieved_at=self._chunks[position].retrieved_at,
                    text=self._chunks[position].text,
                ),
                score,
            )
            for score, position in scored[:k]
        ]
