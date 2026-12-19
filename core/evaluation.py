from collections.abc import Iterable
import math

from core.types import SearchResult


_BASE_METRICS = ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k")
_EXTENDED_METRICS = (*_BASE_METRICS, "map_at_k", "hit_rate_at_k")


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile for a non-empty sorted list."""
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def latency_summary_ms(durations_ms: Iterable[float]) -> dict[str, float | None]:
    """Summarize retrieval latencies in milliseconds (mean, p50, p95)."""
    vals = sorted(float(d) for d in durations_ms)
    if not vals:
        return {"mean_latency_ms": None, "p50_latency_ms": None, "p95_latency_ms": None}
    return {
        "mean_latency_ms": sum(vals) / len(vals),
        "p50_latency_ms": _percentile(vals, 50.0),
        "p95_latency_ms": _percentile(vals, 95.0),
    }


def score_query(
    results: list[SearchResult],
    labels: list[dict],
    k: int,
    *,
    include_extended: bool = False,
) -> dict[str, float | None]:
    keys = _EXTENDED_METRICS if include_extended else _BASE_METRICS
    if not labels:
        return {metric: None for metric in keys}

    whole_files = {
        label["file"]
        for label in labels
        if label.get("page") is None and not label.get("passage_id")
    }
    target_rels: dict[tuple, float] = {}
    for label in labels:
        raw_rel = label.get("relevance", 1.0)
        rel = float(raw_rel)
        if rel < 0:
            raise ValueError("Relevance grade must be non-negative")

        passage_id = label.get("passage_id")
        if passage_id:
            target: tuple = ("passage", str(passage_id))
        else:
            file = label["file"]
            target = ("file", file) if file in whole_files else ("page", file, int(label["page"]))
        target_rels[target] = max(target_rels.get(target, 0.0), rel)

    targets = {target for target, rel in target_rels.items() if rel > 0}
    if not targets:
        return {metric: 0.0 for metric in keys}

    found: set[tuple] = set()
    first_rank = None
    dcg = 0.0
    precisions_at_hits: list[float] = []

    for rank, result in enumerate(results[:k], 1):
        passage_target = ("passage", result.passage.passage_id)
        file_name = result.passage.file_name
        if passage_target in target_rels:
            target = passage_target
        elif file_name in whole_files:
            target = ("file", file_name)
        else:
            target = ("page", file_name, result.passage.page_number)

        if target in targets and target not in found:
            found.add(target)
            dcg += target_rels[target] / math.log2(rank + 1)
            precisions_at_hits.append(len(found) / rank)
            if first_rank is None:
                first_rank = rank

    ideal_rels = sorted((rel for rel in target_rels.values() if rel > 0), reverse=True)[:k]
    idcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))

    scored: dict[str, float | None] = {
        "precision_at_k": len(found) / k,
        "recall_at_k": len(found) / len(targets),
        "mrr": 1 / first_rank if first_rank else 0.0,
        "ndcg_at_k": dcg / idcg if idcg > 0 else 0.0,
    }
    if include_extended:
        ap_denom = min(len(targets), k)
        scored["map_at_k"] = (sum(precisions_at_hits) / ap_denom) if ap_denom > 0 else 0.0
        scored["hit_rate_at_k"] = 1.0 if found else 0.0
    return scored


def average_metrics(
    rows: Iterable[dict[str, float | None]],
    *,
    include_extended: bool = False,
) -> dict[str, float | None]:
    rows = list(rows)
    metrics = _EXTENDED_METRICS if include_extended else _BASE_METRICS
    result: dict[str, float | None] = {}
    for metric in metrics:
        values = [row[metric] for row in rows if row.get(metric) is not None]
        result[metric] = sum(values) / len(values) if values else None
    return result
