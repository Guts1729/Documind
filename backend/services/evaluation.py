"""Evaluation service computing Precision@K, Recall@K, MRR, and nDCG@K."""
from __future__ import annotations

from collections.abc import Sequence
import logging
import time

from backend.config import Settings
from backend.services.retrieval import EmptyCollectionError, SUPPORTED_METHODS
from backend.store.memory import CollectionRecoveryError, InMemoryCollectionStore
from core.evaluation import average_metrics, latency_summary_ms, score_query
from core.retrieval import bm25_search, hybrid_search, semantic_search, tfidf_search


logger = logging.getLogger("documind.evaluation")
DEFAULT_EVAL_METHODS = ("hybrid", "semantic", "bm25", "tfidf")


class EvaluationService:
    """Evaluates labeled query sets against an isolated collection's indexes."""

    def __init__(self, store: InMemoryCollectionStore, settings: Settings | None = None) -> None:
        self._store = store
        self._settings = settings or store._settings

    def evaluate(
        self,
        collection_id: str,
        token: str,
        examples: Sequence[dict],
        *,
        k: int = 5,
        methods: Sequence[str] = DEFAULT_EVAL_METHODS,
        include_extended: bool = False,
    ) -> dict[str, dict[str, float | None]]:
        """Run evaluation across labeled queries and return macro-averaged metrics per method."""
        if k < 1:
            raise ValueError("k must be at least 1")
        if not examples:
            raise ValueError("Provide a non-empty list of evaluation examples")
        if not methods:
            raise ValueError("At least one retrieval method must be specified")
        invalid = [method for method in methods if method not in SUPPORTED_METHODS]
        if invalid:
            raise ValueError(f"Unsupported retrieval method(s): {', '.join(invalid)}")

        validated_examples: list[tuple[str, list[dict]]] = []
        for example in examples:
            if (
                not isinstance(example, dict)
                or not isinstance(example.get("query"), str)
                or not isinstance(example.get("relevant"), list)
            ):
                raise ValueError("Each item needs a query string and a relevant array")
            labels = example["relevant"]
            if not labels or any(
                not isinstance(label, dict) or not isinstance(label.get("file"), str)
                for label in labels
            ):
                raise ValueError("Each relevant label needs a file name and may include a page number")
            if any(
                label.get("page") is not None
                and (not isinstance(label["page"], int) or isinstance(label["page"], bool) or label["page"] < 1)
                for label in labels
            ):
                raise ValueError("Relevant page numbers must be positive integers")
            if any(
                label.get("relevance") is not None
                and (
                    isinstance(label["relevance"], bool)
                    or not isinstance(label["relevance"], (int, float))
                    or label["relevance"] < 0
                )
                for label in labels
            ):
                raise ValueError("Relevance grades must be non-negative numbers")
            validated_examples.append((example["query"], labels))

        started_at = time.monotonic()
        state = self._store.get_collection(collection_id, token)
        with state.lock:
            if hasattr(self._store, "ensure_collection_ready"):
                self._store.ensure_collection_ready(state)
            elif state.recovery_state != "ready":
                raise CollectionRecoveryError("Collection indexes are not ready")
            passages = list(state.passages)
            semantic_index = state.semantic_index
            lexical_index = state.lexical_index
            bm25_index = state.bm25_index

        if not passages:
            raise EmptyCollectionError("Index at least one PDF before evaluating")

        summaries: dict[str, dict[str, float | None]] = {}
        for method in methods:
            rows = []
            durations_ms: list[float] = []
            for query, labels in validated_examples:
                q_start = time.perf_counter()
                if method == "semantic":
                    if semantic_index is None:
                        raise EmptyCollectionError("Semantic index is not available for this collection")
                    results = semantic_search(semantic_index, query, k, lexical_index=lexical_index)
                elif method == "tfidf":
                    results = tfidf_search(passages, query, k, index=lexical_index)
                elif method == "bm25":
                    results = bm25_search(
                        passages,
                        query,
                        k,
                        index=bm25_index,
                        k1=self._settings.BM25_K1,
                        b=self._settings.BM25_B,
                    )
                else:  # hybrid
                    if semantic_index is None:
                        raise EmptyCollectionError("Semantic index is not available for this collection")
                    results = hybrid_search(
                        semantic_index,
                        query,
                        k,
                        lexical_index=lexical_index,
                        bm25_index=bm25_index,
                        rrf_k=self._settings.RRF_K,
                        k1=self._settings.BM25_K1,
                        b=self._settings.BM25_B,
                    )
                durations_ms.append((time.perf_counter() - q_start) * 1000.0)
                rows.append(score_query(results, labels, k, include_extended=include_extended))
            summary = average_metrics(rows, include_extended=include_extended)
            if include_extended:
                summary.update(latency_summary_ms(durations_ms))
            summaries[method] = summary
        duration_ms = round((time.monotonic() - started_at) * 1000, 1)
        logger.info(
            "Evaluated collection=%s queries=%d k=%d methods=%s duration_ms=%.1f",
            collection_id,
            len(validated_examples),
            k,
            ",".join(methods),
            duration_ms,
        )
        return summaries
