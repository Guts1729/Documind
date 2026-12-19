"""CLI entrypoint for executing reproducible DocuMind retrieval benchmarks."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import re
import sys
import time
from typing import Any

import numpy as np

from backend.config import Settings
from benchmarks.runner import (
    build_benchmark_indexes,
    run_ablation_study,
    run_comparative_benchmark,
)
from benchmarks.scalability import run_scalability_benchmark
from benchmarks.validation import DEFAULT_DATASET_DIR, load_and_validate_dataset


DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_REPORTS_DIR = Path(__file__).resolve().parent / "reports"


class DeterministicFakeEmbedder:
    """Offline hash/n-gram projection embedder strictly for deterministic unit tests."""

    _DIM = 128

    def _encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            vec = np.zeros(self._DIM, dtype=np.float32)
            tokens = re.findall(r"[^\W_]+", text.casefold())
            for tok in tokens:
                idx = sum(ord(ch) * (pos + 1) for pos, ch in enumerate(tok)) % self._DIM
                vec[idx] += 1.0
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            else:
                vec[0] = 1.0
            rows.append(vec)
        return np.vstack(rows)

    def encode_document(self, texts: list[str], **_kwargs) -> np.ndarray:
        return self._encode(texts)

    def encode_query(self, texts: list[str], **_kwargs) -> np.ndarray:
        return self._encode(texts)


def _pkg_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def collect_environment_info(
    *,
    model_name: str,
    model_load_ms: float,
    is_real_model: bool,
    embedder_label: str,
    seed: int,
) -> dict[str, Any]:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "seed": seed,
        "model_name": model_name,
        "is_real_model": is_real_model,
        "embedder_label": embedder_label,
        "model_load_ms": round(model_load_ms, 2),
        "packages": {
            "numpy": _pkg_version("numpy"),
            "faiss_cpu": _pkg_version("faiss-cpu"),
            "scikit_learn": _pkg_version("scikit-learn"),
            "rank_bm25": _pkg_version("rank-bm25"),
            "sentence_transformers": _pkg_version("sentence-transformers"),
            "torch": _pkg_version("torch"),
        },
    }


def _fmt(val: float | None, digits: int = 3) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def render_markdown_summary(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    ds = payload["dataset"]
    comp = payload["comparative"]
    ablation = payload["ablation"]
    scalability = payload.get("scalability")

    lines = [
        "# DocuMind Phase 6 Benchmark Summary",
        "",
        f"- **Generated (UTC)**: `{env['generated_at_utc']}`",
        f"- **Dataset**: `{ds['dataset_name']}` v`{ds['dataset_version']}` ({ds['document_count']} docs, {ds['passage_count']} passages, {ds['query_count']} queries)",
        f"- **Embedder**: `{env['embedder_label']}` (`is_real_model={env['is_real_model']}`, `model_load_ms={env['model_load_ms']}`)",
        f"- **Environment**: `{env['platform']}`, Python `{env['python_version']}`, CPUs `{env['cpu_count']}`",
        f"- **Retrieval defaults**: `k1={payload['config']['bm25_k1']}`, `b={payload['config']['bm25_b']}`, `rrf_k={payload['config']['rrf_k']}`, `iterations={comp['iterations']}`",
        "",
        "## Comparative Results",
        "",
    ]

    for k_str, block in comp["results_by_k"].items():
        lines.extend(
            [
                f"### K = {k_str}",
                "",
                "| Method | Precision@K | Recall@K | MRR | nDCG@K | MAP@K | Hit Rate@K | p50 (ms) | p95 (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for method in ("semantic", "bm25", "tfidf", "hybrid"):
            m = block["methods"][method]
            lines.append(
                f"| {method} | {_fmt(m['precision_at_k'])} | {_fmt(m['recall_at_k'])} | "
                f"{_fmt(m['mrr'])} | {_fmt(m['ndcg_at_k'])} | {_fmt(m['map_at_k'])} | "
                f"{_fmt(m['hit_rate_at_k'])} | {_fmt(m['p50_latency_ms'], 2)} | {_fmt(m['p95_latency_ms'], 2)} |"
            )
        lines.append("")

    primary_k = str(comp["primary_k"])
    primary_cats = comp["results_by_k"][primary_k]["by_category"]
    lines.extend([f"## Category Breakdown (K = {primary_k})", ""])
    lines.append("| Category | Queries | Semantic nDCG | BM25 nDCG | TF-IDF nDCG | Hybrid nDCG | Semantic MRR | BM25 MRR | Hybrid MRR |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cat in ds["categories"]:
        q_count = primary_cats["hybrid"][cat]["query_count"]
        lines.append(
            f"| {cat} | {q_count} | "
            f"{_fmt(primary_cats['semantic'][cat]['ndcg_at_k'])} | "
            f"{_fmt(primary_cats['bm25'][cat]['ndcg_at_k'])} | "
            f"{_fmt(primary_cats['tfidf'][cat]['ndcg_at_k'])} | "
            f"{_fmt(primary_cats['hybrid'][cat]['ndcg_at_k'])} | "
            f"{_fmt(primary_cats['semantic'][cat]['mrr'])} | "
            f"{_fmt(primary_cats['bm25'][cat]['mrr'])} | "
            f"{_fmt(primary_cats['hybrid'][cat]['mrr'])} |"
        )
    lines.append("")

    lines.extend(
        [
            f"## Ablation Study (K = {ablation['k']})",
            "",
            "| Variant | Precision@K | Recall@K | MRR | nDCG@K | Def MRR | Def nDCG | Concept nDCG |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for var_key, var_data in ablation["variants"].items():
        ov = var_data["overall"]
        cats = var_data["by_category"]
        def_mrr = cats.get("technical_definition", {}).get("mrr")
        def_ndcg = cats.get("technical_definition", {}).get("ndcg_at_k")
        conc_ndcg = cats.get("conceptual_semantic", {}).get("ndcg_at_k")
        lines.append(
            f"| {var_data['label']} | {_fmt(ov['precision_at_k'])} | {_fmt(ov['recall_at_k'])} | "
            f"{_fmt(ov['mrr'])} | {_fmt(ov['ndcg_at_k'])} | "
            f"{_fmt(def_mrr)} | {_fmt(def_ndcg)} | {_fmt(conc_ndcg)} |"
        )
    lines.append("")

    if scalability and scalability.get("tiers"):
        lines.extend(
            [
                f"## Scalability & Latency (K = {scalability['k']}, iterations = {scalability['iterations']})",
                "",
                "| Passages | Sem Build (ms) | BM25 Build (ms) | Peak Traced (MiB) | Sem p50/p95 (ms) | BM25 p50/p95 (ms) | TF-IDF p50/p95 (ms) | Hybrid p50/p95 (ms) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for tier in scalability["tiers"]:
            lat = tier["retrieval_latency_ms"]
            bld = tier["index_build_ms"]
            lines.append(
                f"| {tier['passage_count']} | {_fmt(bld['semantic'], 1)} | {_fmt(bld['bm25'], 1)} | "
                f"{_fmt(tier['memory']['traced_peak_mb'], 2)} | "
                f"{_fmt(lat['semantic']['p50_latency_ms'], 2)} / {_fmt(lat['semantic']['p95_latency_ms'], 2)} | "
                f"{_fmt(lat['bm25']['p50_latency_ms'], 2)} / {_fmt(lat['bm25']['p95_latency_ms'], 2)} | "
                f"{_fmt(lat['tfidf']['p50_latency_ms'], 2)} / {_fmt(lat['tfidf']['p95_latency_ms'], 2)} | "
                f"{_fmt(lat['hybrid']['p50_latency_ms'], 2)} / {_fmt(lat['hybrid']['p95_latency_ms'], 2)} |"
            )
        lines.append("")

    return "\n".join(lines)


def execute_full_benchmark(
    *,
    dataset_dir: Path | None = None,
    output_dir: Path | None = None,
    report_dir: Path | None = None,
    model: Any | None = None,
    model_name: str | None = None,
    use_fake_embedder: bool = False,
    k_values: Sequence[int] = (3, 5, 10),
    primary_k: int = 5,
    iterations: int = 3,
    scalability_sizes: Sequence[int] = (100, 1000, 5000),
    scalability_iterations: int = 5,
    seed: int = 42,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run dataset validation, comparative evaluation, ablations, scalability, and export artifacts."""
    random.seed(seed)
    np.random.seed(seed)

    cfg = settings or Settings(_env_file=None)
    resolved_model_name = model_name or cfg.MODEL_NAME
    resolved_output_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    resolved_report_dir = Path(report_dir or DEFAULT_REPORTS_DIR)

    dataset = load_and_validate_dataset(dataset_dir or DEFAULT_DATASET_DIR)

    if model is not None:
        loaded_model = model
        model_load_ms = 0.0
        is_real_model = not isinstance(model, DeterministicFakeEmbedder)
        embedder_label = resolved_model_name if is_real_model else f"injected:{type(model).__name__}"
    elif use_fake_embedder:
        t_load = time.perf_counter()
        loaded_model = DeterministicFakeEmbedder()
        model_load_ms = (time.perf_counter() - t_load) * 1000.0
        is_real_model = False
        embedder_label = "offline-fake-embedder (DeterministicFakeEmbedder)"
    else:
        from sentence_transformers import SentenceTransformer

        cache_folder = str(cfg.MODEL_CACHE_DIR) if cfg.MODEL_CACHE_DIR else None
        t_load = time.perf_counter()
        loaded_model = SentenceTransformer(resolved_model_name, cache_folder=cache_folder)
        model_load_ms = (time.perf_counter() - t_load) * 1000.0
        is_real_model = True
        embedder_label = resolved_model_name

    indexes = build_benchmark_indexes(
        dataset.passages,
        loaded_model,
        k1=cfg.BM25_K1,
        b=cfg.BM25_B,
    )
    comparative = run_comparative_benchmark(
        dataset,
        loaded_model,
        k_values=k_values,
        primary_k=primary_k,
        iterations=iterations,
        rrf_k=cfg.RRF_K,
        k1=cfg.BM25_K1,
        b=cfg.BM25_B,
        indexes=indexes,
    )
    ablation = run_ablation_study(
        dataset,
        loaded_model,
        k=comparative["primary_k"],
        iterations=iterations,
        k1=cfg.BM25_K1,
        b=cfg.BM25_B,
        indexes=indexes,
    )
    scalability = (
        run_scalability_benchmark(
            loaded_model,
            sizes=scalability_sizes,
            k=comparative["primary_k"],
            iterations=scalability_iterations,
            seed=seed,
            k1=cfg.BM25_K1,
            b=cfg.BM25_B,
            rrf_k=cfg.RRF_K,
        )
        if any(int(s) > 0 for s in scalability_sizes)
        else {"seed": seed, "k": comparative["primary_k"], "iterations": 0, "sizes": [], "tiers": []}
    )

    payload: dict[str, Any] = {
        "environment": collect_environment_info(
            model_name=resolved_model_name,
            model_load_ms=model_load_ms,
            is_real_model=is_real_model,
            embedder_label=embedder_label,
            seed=seed,
        ),
        "config": {
            "bm25_k1": cfg.BM25_K1,
            "bm25_b": cfg.BM25_B,
            "rrf_k": cfg.RRF_K,
        },
        "dataset": {
            "dataset_name": dataset.dataset_name,
            "dataset_version": dataset.dataset_version,
            "seed": dataset.seed,
            "provenance": dataset.provenance,
            "categories": list(dataset.categories),
            "document_count": len(dataset.documents),
            "passage_count": len(dataset.passages),
            "query_count": len(dataset.queries),
        },
        "comparative": comparative,
        "ablation": ablation,
        "scalability": scalability,
    }

    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    resolved_report_dir.mkdir(parents=True, exist_ok=True)

    json_path = resolved_output_dir / "latest_benchmark.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Export comparative CSV
    comp_rows = []
    for k_str, block in comparative["results_by_k"].items():
        for method, m in block["methods"].items():
            comp_rows.append(
                {
                    "k": k_str,
                    "method": method,
                    "precision_at_k": m["precision_at_k"],
                    "recall_at_k": m["recall_at_k"],
                    "mrr": m["mrr"],
                    "ndcg_at_k": m["ndcg_at_k"],
                    "map_at_k": m["map_at_k"],
                    "hit_rate_at_k": m["hit_rate_at_k"],
                    "mean_latency_ms": m["mean_latency_ms"],
                    "p50_latency_ms": m["p50_latency_ms"],
                    "p95_latency_ms": m["p95_latency_ms"],
                }
            )
    _write_csv(
        resolved_output_dir / "comparative_metrics.csv",
        list(comp_rows[0].keys()),
        comp_rows,
    )

    # Export category CSV across K values
    cat_rows = []
    for k_str, block in comparative["results_by_k"].items():
        for method, cat_map in block["by_category"].items():
            for cat, m in cat_map.items():
                cat_rows.append(
                    {
                        "k": k_str,
                        "method": method,
                        "category": cat,
                        "query_count": m["query_count"],
                        "precision_at_k": m["precision_at_k"],
                        "recall_at_k": m["recall_at_k"],
                        "mrr": m["mrr"],
                        "ndcg_at_k": m["ndcg_at_k"],
                        "map_at_k": m["map_at_k"],
                        "hit_rate_at_k": m["hit_rate_at_k"],
                    }
                )
    _write_csv(
        resolved_output_dir / "category_metrics.csv",
        list(cat_rows[0].keys()),
        cat_rows,
    )

    # Export ablation CSV
    ab_rows = []
    for key, var_data in ablation["variants"].items():
        ov = var_data["overall"]
        ab_rows.append(
            {
                "variant": key,
                "label": var_data["label"],
                "rrf_k": var_data["rrf_k"],
                "precision_at_k": ov["precision_at_k"],
                "recall_at_k": ov["recall_at_k"],
                "mrr": ov["mrr"],
                "ndcg_at_k": ov["ndcg_at_k"],
                "map_at_k": ov["map_at_k"],
                "hit_rate_at_k": ov["hit_rate_at_k"],
                "p50_latency_ms": ov["p50_latency_ms"],
                "p95_latency_ms": ov["p95_latency_ms"],
            }
        )
    _write_csv(
        resolved_output_dir / "ablation_metrics.csv",
        list(ab_rows[0].keys()),
        ab_rows,
    )

    # Export scalability CSV
    scale_rows = []
    for tier in scalability.get("tiers", []):
        for method, lat in tier["retrieval_latency_ms"].items():
            scale_rows.append(
                {
                    "passage_count": tier["passage_count"],
                    "method": method,
                    "semantic_build_ms": tier["index_build_ms"]["semantic"],
                    "tfidf_build_ms": tier["index_build_ms"]["tfidf"],
                    "bm25_build_ms": tier["index_build_ms"]["bm25"],
                    "traced_peak_mb": tier["memory"]["traced_peak_mb"],
                    "mean_latency_ms": lat["mean_latency_ms"],
                    "p50_latency_ms": lat["p50_latency_ms"],
                    "p95_latency_ms": lat["p95_latency_ms"],
                }
            )
    if scale_rows:
        _write_csv(
            resolved_output_dir / "scalability_metrics.csv",
            list(scale_rows[0].keys()),
            scale_rows,
        )

    md_path = resolved_report_dir / "latest_benchmark_report.md"
    md_path.write_text(render_markdown_summary(payload), encoding="utf-8")
    return payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DocuMind Phase 6 reproducible retrieval benchmarks.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--fake-embedder", action="store_true", help="Use offline fake embedder instead of SentenceTransformer.")
    parser.add_argument("--k-values", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--primary-k", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--scalability-sizes", type=int, nargs="+", default=[100, 1000, 5000])
    parser.add_argument("--scalability-iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    payload = execute_full_benchmark(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        report_dir=args.report_dir,
        model_name=args.model_name,
        use_fake_embedder=args.fake_embedder,
        k_values=args.k_values,
        primary_k=args.primary_k,
        iterations=args.iterations,
        scalability_sizes=args.scalability_sizes,
        scalability_iterations=args.scalability_iterations,
        seed=args.seed,
    )
    print(
        f"Benchmark completed: embedder={payload['environment']['embedder_label']} "
        f"queries={payload['dataset']['query_count']} "
        f"primary_k={payload['comparative']['primary_k']} "
        f"output={args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
