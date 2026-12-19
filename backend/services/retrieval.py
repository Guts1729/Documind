"""Retrieval and index-building service wrapping core.retrieval and core.highlighting."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
import time
from typing import Any

from backend.config import Settings
from backend.store.memory import CollectionRecoveryError, InMemoryCollectionStore
from core.highlighting import relevant_excerpt, relevant_fields
from core.retrieval import (
    BM25Index,
    SemanticIndex,
    bm25_search,
    build_bm25_index,
    build_lexical_index,
    build_semantic_index,
    hybrid_search,
    semantic_search,
    tfidf_search,
)
from core.types import Passage, SearchResult


logger = logging.getLogger("documind.retrieval")


SUPPORTED_METHODS = ("semantic", "tfidf", "bm25", "hybrid")
DEFAULT_METHODS = ("hybrid",)


class EmptyCollectionError(ValueError):
    """Raised when search or evaluation is requested on an empty collection."""


@dataclass(frozen=True)
class CollectionIndexes:
    """Consistent set of semantic, TF-IDF, and BM25 indexes for a collection."""

    semantic_index: SemanticIndex | None
    lexical_index: Any
    bm25_index: BM25Index | None


@dataclass(frozen=True)
class SearchHitData:
    """Backend search hit enriched with document_id, excerpt, and relevant fields."""

    passage_id: str
    document_id: str
    file_name: str
    page_number: int
    text: str
    score: float
    rank: int
    method: str
    excerpt: str
    fields: list[tuple[str, str]]


class RetrievalService:
    """Coordinates index construction and search over isolated collections."""

    def __init__(
        self,
        store: InMemoryCollectionStore,
        model: Any,
        settings: Settings | None = None,
    ) -> None:
        self._store = store
        self._model = model
        self._settings = settings or store._settings

    def build_indexes(self, passages: list[Passage]) -> CollectionIndexes:
        """Build fresh semantic, TF-IDF, and BM25 indexes for the supplied passages."""
        if not passages:
            return CollectionIndexes(semantic_index=None, lexical_index=None, bm25_index=None)
        semantic_index = build_semantic_index(passages, self._model)
        lexical_index = build_lexical_index(passages)
        bm25_index = build_bm25_index(
            passages,
            k1=self._settings.BM25_K1,
            b=self._settings.BM25_B,
        )
        return CollectionIndexes(
            semantic_index=semantic_index,
            lexical_index=lexical_index,
            bm25_index=bm25_index,
        )

    def _enrich_hit(
        self,
        result: SearchResult,
        query: str,
        passage_doc_ids: dict[str, str],
        *,
        include_fields: bool,
    ) -> SearchHitData:
        passage = result.passage
        excerpt = result.excerpt or relevant_excerpt(passage.text, query, self._model)
        fields = relevant_fields(passage.text, query, self._model) if include_fields else []
        return SearchHitData(
            passage_id=passage.passage_id,
            document_id=passage_doc_ids.get(passage.passage_id, ""),
            file_name=passage.file_name,
            page_number=passage.page_number,
            text=passage.text,
            score=result.score,
            rank=result.rank,
            method=result.method,
            excerpt=excerpt,
            fields=fields,
        )

    def search(
        self,
        collection_id: str,
        token: str,
        query: str,
        *,
        k: int = 5,
        methods: Sequence[str] = DEFAULT_METHODS,
        include_fields: bool = True,
    ) -> dict[str, list[SearchHitData]]:
        """Run requested retrieval methods against a verified collection."""
        if k < 1:
            raise ValueError("k must be at least 1")
        if not methods:
            raise ValueError("At least one retrieval method must be specified")
        invalid = [method for method in methods if method not in SUPPORTED_METHODS]
        if invalid:
            raise ValueError(f"Unsupported retrieval method(s): {', '.join(invalid)}")

        started_at = time.monotonic()
        state = self._store.get_collection(collection_id, token)
        with state.lock:
            if hasattr(self._store, "ensure_collection_ready"):
                self._store.ensure_collection_ready(state)
            elif state.recovery_state != "ready":
                raise CollectionRecoveryError("Collection indexes are not ready")
            passages = list(state.passages)
            passage_doc_ids = dict(state.passage_document_ids)
            semantic_index = state.semantic_index
            lexical_index = state.lexical_index
            bm25_index = state.bm25_index

        if not passages:
            raise EmptyCollectionError("Index at least one PDF before searching")

        cleaned_query = query.strip()
        if not cleaned_query:
            return {method: [] for method in methods}

        output: dict[str, list[SearchHitData]] = {}
        for method in methods:
            if method == "semantic":
                if semantic_index is None:
                    raise EmptyCollectionError("Semantic index is not available for this collection")
                raw_results = semantic_search(semantic_index, cleaned_query, k, lexical_index=lexical_index)
            elif method == "tfidf":
                raw_results = tfidf_search(passages, cleaned_query, k, index=lexical_index)
            elif method == "bm25":
                raw_results = bm25_search(
                    passages,
                    cleaned_query,
                    k,
                    index=bm25_index,
                    k1=self._settings.BM25_K1,
                    b=self._settings.BM25_B,
                )
            else:  # hybrid
                if semantic_index is None:
                    raise EmptyCollectionError("Semantic index is not available for this collection")
                raw_results = hybrid_search(
                    semantic_index,
                    cleaned_query,
                    k,
                    lexical_index=lexical_index,
                    bm25_index=bm25_index,
                    rrf_k=self._settings.RRF_K,
                    k1=self._settings.BM25_K1,
                    b=self._settings.BM25_B,
                )
            output[method] = [
                self._enrich_hit(hit, cleaned_query, passage_doc_ids, include_fields=include_fields)
                for hit in raw_results
            ]
        duration_ms = round((time.monotonic() - started_at) * 1000, 1)
        counts = {method: len(hits) for method, hits in output.items()}
        logger.info(
            "Search collection=%s k=%d methods=%s hits=%s duration_ms=%.1f",
            collection_id,
            k,
            ",".join(methods),
            counts,
            duration_ms,
        )
        return output
