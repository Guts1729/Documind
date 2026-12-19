"""Comparative and ablation retrieval benchmarking engine."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import time
from typing import Any

from benchmarks.validation import BenchmarkDataset, BenchmarkQuery
from core.evaluation import average_metrics, latency_summary_ms, score_query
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


COMPARATIVE_METHODS = ("semantic", "bm25", "tfidf", "hybrid")


@dataclass(frozen=True)
class PrebuiltBenchmarkIndexes:
    """Indexes constructed once for fair comparative and ablation benchmarking."""

    passages: list[Passage]
    semantic_index: SemanticIndex
    lexical_index: Any
    bm25_index: BM25Index | None
    semantic_build_ms: float
    tfidf_build_ms: float
    bm25_build_ms: float


def build_benchmark_indexes(
    passages: Sequence[Passage],
    model: Any,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> PrebuiltBenchmarkIndexes:
    """Construct semantic, TF-IDF, and BM25 indexes and record build durations."""
    passage_list = list(passages)

    t0 = time.perf_counter()
    semantic_index = build_semantic_index(passage_list, model)
    semantic_build_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    lexical_index = build_lexical_index(passage_list)
    tfidf_build_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    bm25_index = build_bm25_index(passage_list, k1=k1, b=b)
    bm25_build_ms = (time.perf_counter() - t2) * 1000.0

    return PrebuiltBenchmarkIndexes(
        passages=passage_list,
        semantic_index=semantic_index,
        lexical_index=lexical_index,
        bm25_index=bm25_index,
        semantic_build_ms=semantic_build_ms,
        tfidf_build_ms=tfidf_build_ms,
        bm25_build_ms=bm25_build_ms,
    )


def _execute_variant(
    variant: str,
    indexes: PrebuiltBenchmarkIndexes,
    query: str,
    k: int,
    *,
    rrf_k: int = 60,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[SearchResult]:
    if variant == "semantic":
        return semantic_search(
            indexes.semantic_index,
            query,
            k,
            lexical_index=indexes.lexical_index,
            definition_aware=True,
        )
    if variant == "semantic_no_def":
        return semantic_search(
            indexes.semantic_index,
            query,
            k,
            lexical_index=indexes.lexical_index,
            definition_aware=False,
        )
    if variant == "tfidf":
        return tfidf_search(indexes.passages, query, k, index=indexes.lexical_index)
    if variant == "bm25":
        return bm25_search(
            indexes.passages,
            query,
            k,
            index=indexes.bm25_index,
            k1=k1,
            b=b,
        )
    if variant == "hybrid_no_def":
        return hybrid_search(
            indexes.semantic_index,
            query,
            k,
            lexical_index=indexes.lexical_index,
            bm25_index=indexes.bm25_index,
            rrf_k=rrf_k,
            k1=k1,
            b=b,
            definition_aware=False,
        )
    if variant == "hybrid":
        return hybrid_search(
            indexes.semantic_index,
            query,
            k,
            lexical_index=indexes.lexical_index,
            bm25_index=indexes.bm25_index,
            rrf_k=rrf_k,
            k1=k1,
            b=b,
            definition_aware=True,
        )
    raise ValueError(f"Unsupported benchmark retrieval variant: {variant}")


def _evaluate_variant(
    variant: str,
    indexes: PrebuiltBenchmarkIndexes,
    queries: Sequence[BenchmarkQuery],
    *,
    k: int,
    iterations: int,
    rrf_k: int = 60,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[str, Any]:
    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    # Warmup pass excludes cold first-query effects from warm retrieval percentiles.
    if queries:
        _execute_variant(variant, indexes, queries[0].query, k, rrf_k=rrf_k, k1=k1, b=b)

    all_durations_ms: list[float] = []
    iteration_mean_ms: list[float] = []
    latest_hits_by_query: dict[str, list[SearchResult]] = {}

    for it_idx in range(iterations):
        iter_durations: list[float] = []
        for bq in queries:
            start = time.perf_counter()
            hits = _execute_variant(variant, indexes, bq.query, k, rrf_k=rrf_k, k1=k1, b=b)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            iter_durations.append(elapsed_ms)
            all_durations_ms.append(elapsed_ms)
            if it_idx == 0:
                latest_hits_by_query[bq.query_id] = hits
        if iter_durations:
            iteration_mean_ms.append(sum(iter_durations) / len(iter_durations))

    per_query_scores: dict[str, dict[str, float | None]] = {}
    category_rows: dict[str, list[dict[str, float | None]]] = {}
    all_rows: list[dict[str, float | None]] = []

    for bq in queries:
        labels = [rel.to_label_dict() for rel in bq.relevant]
        hits = latest_hits_by_query[bq.query_id]
        scored = score_query(hits, labels, k, include_extended=True)
        per_query_scores[bq.query_id] = scored
        all_rows.append(scored)
        category_rows.setdefault(bq.category, []).append(scored)

    overall = average_metrics(all_rows, include_extended=True)
    overall.update(latency_summary_ms(all_durations_ms))
    overall["min_iter_mean_latency_ms"] = min(iteration_mean_ms) if iteration_mean_ms else None
    overall["max_iter_mean_latency_ms"] = max(iteration_mean_ms) if iteration_mean_ms else None

    by_category = {
        cat: {
            "query_count": len(rows),
            **average_metrics(rows, include_extended=True),
        }
        for cat, rows in category_rows.items()
    }

    return {
        "overall": overall,
        "by_category": by_category,
        "per_query_scores": per_query_scores,
        "hits_by_query": latest_hits_by_query,
    }


def run_comparative_benchmark(
    dataset: BenchmarkDataset,
    model: Any,
    *,
    k_values: Sequence[int] = (3, 5, 10),
    primary_k: int = 5,
    iterations: int = 3,
    rrf_k: int = 60,
    k1: float = 1.5,
    b: float = 0.75,
    indexes: PrebuiltBenchmarkIndexes | None = None,
) -> dict[str, Any]:
    """Evaluate semantic, BM25, TF-IDF, and hybrid retrieval on identical corpus & queries."""
    built = indexes or build_benchmark_indexes(dataset.passages, model, k1=k1, b=b)
    sorted_ks = tuple(sorted({int(k) for k in k_values if int(k) >= 1}))
    if not sorted_ks:
        raise ValueError("At least one positive K value is required")
    resolved_primary_k = primary_k if primary_k in sorted_ks else sorted_ks[0]

    results_by_k: dict[str, dict[str, Any]] = {}
    primary_hits: dict[str, dict[str, list[dict[str, Any]]]] = {
        bq.query_id: {} for bq in dataset.queries
    }
    primary_scores: dict[str, dict[str, dict[str, float | None]]] = {
        bq.query_id: {} for bq in dataset.queries
    }

    for k in sorted_ks:
        method_summaries: dict[str, Any] = {}
        category_summaries: dict[str, dict[str, Any]] = {}
        for method in COMPARATIVE_METHODS:
            eval_out = _evaluate_variant(
                method,
                built,
                dataset.queries,
                k=k,
                iterations=iterations,
                rrf_k=rrf_k,
                k1=k1,
                b=b,
            )
            method_summaries[method] = eval_out["overall"]
            category_summaries[method] = eval_out["by_category"]
            if k == resolved_primary_k:
                for qid, hits in eval_out["hits_by_query"].items():
                    primary_hits[qid][method] = [
                        {
                            "rank": hit.rank,
                            "passage_id": hit.passage.passage_id,
                            "file_name": hit.passage.file_name,
                            "page_number": hit.passage.page_number,
                            "score": round(hit.score, 6),
                            "excerpt": hit.excerpt or hit.passage.text[:220],
                        }
                        for hit in hits
                    ]
                for qid, q_score in eval_out["per_query_scores"].items():
                    primary_scores[qid][method] = q_score

        results_by_k[str(k)] = {
            "k": k,
            "methods": method_summaries,
            "by_category": category_summaries,
        }

    passage_text_map = {p.passage_id: p.text for p in dataset.passages}
    query_inspection = [
        {
            "query_id": bq.query_id,
            "category": bq.category,
            "query": bq.query,
            "relevant": [
                {
                    "document_id": rel.document_id,
                    "file_name": rel.file_name,
                    "page_number": rel.page_number,
                    "passage_id": rel.passage_id,
                    "relevance": rel.relevance,
                    "text": passage_text_map.get(rel.passage_id, ""),
                }
                for rel in bq.relevant
            ],
            "scores_at_primary_k": primary_scores[bq.query_id],
            "retrieved_at_primary_k": primary_hits[bq.query_id],
        }
        for bq in dataset.queries
    ]

    return {
        "k_values": list(sorted_ks),
        "primary_k": resolved_primary_k,
        "iterations": iterations,
        "index_build_ms": {
            "semantic": round(built.semantic_build_ms, 3),
            "tfidf": round(built.tfidf_build_ms, 3),
            "bm25": round(built.bm25_build_ms, 3),
        },
        "results_by_k": results_by_k,
        "query_inspection": query_inspection,
    }


def run_ablation_study(
    dataset: BenchmarkDataset,
    model: Any,
    *,
    k: int = 5,
    iterations: int = 3,
    rrf_k_values: Sequence[int] = (20, 60, 100),
    k1: float = 1.5,
    b: float = 0.75,
    indexes: PrebuiltBenchmarkIndexes | None = None,
) -> dict[str, Any]:
    """Run controlled component ablations (Semantic, BM25, TF-IDF, Hybrid +/- definition boost, RRF k)."""
    built = indexes or build_benchmark_indexes(dataset.passages, model, k1=k1, b=b)
    ablation_specs = (
        ("semantic_no_def", "Semantic alone (definition_aware=False)", "semantic_no_def", 60),
        ("semantic", "Semantic alone (definition_aware=True)", "semantic", 60),
        ("bm25", "BM25 alone", "bm25", 60),
        ("tfidf", "TF-IDF alone", "tfidf", 60),
        ("hybrid_no_def", "Hybrid RRF (definition_aware=False, rrf_k=60)", "hybrid_no_def", 60),
        ("hybrid", "Hybrid RRF + definition-aware (rrf_k=60, default)", "hybrid", 60),
    )

    variants: dict[str, Any] = {}
    for key, label, variant, rrf_k in ablation_specs:
        out = _evaluate_variant(
            variant,
            built,
            dataset.queries,
            k=k,
            iterations=iterations,
            rrf_k=rrf_k,
            k1=k1,
            b=b,
        )
        variants[key] = {
            "label": label,
            "rrf_k": rrf_k,
            "overall": out["overall"],
            "by_category": out["by_category"],
        }

    rrf_sweep: dict[str, Any] = {}
    for rk in rrf_k_values:
        out = _evaluate_variant(
            "hybrid",
            built,
            dataset.queries,
            k=k,
            iterations=iterations,
            rrf_k=int(rk),
            k1=k1,
            b=b,
        )
        rrf_sweep[str(rk)] = {
            "rrf_k": int(rk),
            "overall": out["overall"],
            "by_category": out["by_category"],
        }

    return {
        "k": k,
        "iterations": iterations,
        "variants": variants,
        "rrf_k_sweep": rrf_sweep,
    }
