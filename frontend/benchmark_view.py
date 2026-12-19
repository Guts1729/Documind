"""Streamlit sub-panel for viewing and exporting pre-generated Phase 6 benchmark artifacts."""
from __future__ import annotations

import csv
import io
import json
from typing import Any

import streamlit as st


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _comparative_csv(comparative: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "k",
            "method",
            "precision_at_k",
            "recall_at_k",
            "mrr",
            "ndcg_at_k",
            "map_at_k",
            "hit_rate_at_k",
            "mean_latency_ms",
            "p50_latency_ms",
            "p95_latency_ms",
        ],
    )
    writer.writeheader()
    for k_str, block in comparative.get("results_by_k", {}).items():
        for method, metrics in block.get("methods", {}).items():
            writer.writerow(
                {
                    "k": k_str,
                    "method": method,
                    "precision_at_k": metrics.get("precision_at_k"),
                    "recall_at_k": metrics.get("recall_at_k"),
                    "mrr": metrics.get("mrr"),
                    "ndcg_at_k": metrics.get("ndcg_at_k"),
                    "map_at_k": metrics.get("map_at_k"),
                    "hit_rate_at_k": metrics.get("hit_rate_at_k"),
                    "mean_latency_ms": metrics.get("mean_latency_ms"),
                    "p50_latency_ms": metrics.get("p50_latency_ms"),
                    "p95_latency_ms": metrics.get("p95_latency_ms"),
                }
            )
    return buf.getvalue()


def render_benchmark_viewer(payload: dict[str, Any]) -> None:
    """Render comparative metrics, category breakdowns, ablations, scalability, and query inspection."""
    env = payload.get("environment", {})
    dataset = payload.get("dataset", {})
    comparative = payload.get("comparative", {})
    ablation = payload.get("ablation", {})
    scalability = payload.get("scalability", {})

    real_label = "Real model" if env.get("is_real_model") else "Offline fake embedder"
    st.caption(
        f"Dataset `{dataset.get('dataset_name', 'benchmark')}` v{dataset.get('dataset_version', '?')} · "
        f"{dataset.get('document_count', 0)} docs · {dataset.get('passage_count', 0)} passages · "
        f"{dataset.get('query_count', 0)} queries · {real_label} (`{env.get('embedder_label', 'unknown')}`)"
    )

    results_by_k = comparative.get("results_by_k", {})
    k_options = list(results_by_k.keys())
    if not k_options:
        st.info("Benchmark artifact contains no comparative results.")
        return

    default_k = str(comparative.get("primary_k", k_options[0]))
    default_idx = k_options.index(default_k) if default_k in k_options else 0
    selected_k = st.selectbox("Benchmark Top-K", options=k_options, index=default_idx, key="bm_k_select")
    k_block = results_by_k[selected_k]
    methods_map = k_block.get("methods", {})

    st.markdown(f"**Comparative retrieval metrics (K = {selected_k})**")
    comp_rows = []
    chart_data: dict[str, dict[str, float]] = {}
    for method in ("semantic", "bm25", "tfidf", "hybrid"):
        if method not in methods_map:
            continue
        m = methods_map[method]
        comp_rows.append(
            {
                "Method": method,
                "Precision@K": _fmt(m.get("precision_at_k")),
                "Recall@K": _fmt(m.get("recall_at_k")),
                "MRR": _fmt(m.get("mrr")),
                "nDCG@K": _fmt(m.get("ndcg_at_k")),
                "MAP@K": _fmt(m.get("map_at_k")),
                "Hit Rate@K": _fmt(m.get("hit_rate_at_k")),
                "p50 (ms)": _fmt(m.get("p50_latency_ms"), 2),
                "p95 (ms)": _fmt(m.get("p95_latency_ms"), 2),
            }
        )
        chart_data[method] = {
            "nDCG@K": float(m.get("ndcg_at_k") or 0.0),
            "MRR": float(m.get("mrr") or 0.0),
            "MAP@K": float(m.get("map_at_k") or 0.0),
        }
    st.table(comp_rows)
    if chart_data:
        st.bar_chart(chart_data)

    # Category filter & breakdown
    categories = list(dataset.get("categories", []))
    selected_cat = st.selectbox(
        "Filter by query category",
        options=["All categories", *categories],
        key="bm_cat_select",
    )
    by_cat = k_block.get("by_category", {})
    visible_cats = categories if selected_cat == "All categories" else [selected_cat]
    cat_rows = []
    for cat in visible_cats:
        q_cnt = by_cat.get("hybrid", {}).get(cat, {}).get("query_count", 0)
        cat_rows.append(
            {
                "Category": cat,
                "Queries": q_cnt,
                "Semantic nDCG": _fmt(by_cat.get("semantic", {}).get(cat, {}).get("ndcg_at_k")),
                "BM25 nDCG": _fmt(by_cat.get("bm25", {}).get(cat, {}).get("ndcg_at_k")),
                "TF-IDF nDCG": _fmt(by_cat.get("tfidf", {}).get(cat, {}).get("ndcg_at_k")),
                "Hybrid nDCG": _fmt(by_cat.get("hybrid", {}).get(cat, {}).get("ndcg_at_k")),
                "Hybrid MRR": _fmt(by_cat.get("hybrid", {}).get(cat, {}).get("mrr")),
            }
        )
    if cat_rows:
        st.markdown(f"**Query-category performance (K = {selected_k})**")
        st.table(cat_rows)

    # Ablation & scalability summaries
    ab_variants = ablation.get("variants", {})
    if ab_variants:
        st.markdown(f"**Ablation study (K = {ablation.get('k', selected_k)})**")
        ab_rows = []
        for var_data in ab_variants.values():
            ov = var_data.get("overall", {})
            def_cats = var_data.get("by_category", {}).get("technical_definition", {})
            ab_rows.append(
                {
                    "Variant": var_data.get("label", ""),
                    "MRR": _fmt(ov.get("mrr")),
                    "nDCG@K": _fmt(ov.get("ndcg_at_k")),
                    "MAP@K": _fmt(ov.get("map_at_k")),
                    "Def MRR": _fmt(def_cats.get("mrr")),
                    "Def nDCG@K": _fmt(def_cats.get("ndcg_at_k")),
                }
            )
        st.table(ab_rows)

    tiers = scalability.get("tiers", [])
    if tiers:
        st.markdown("**Scalability & warm latency across corpus sizes**")
        scale_rows = []
        for tier in tiers:
            lat = tier.get("retrieval_latency_ms", {})
            bld = tier.get("index_build_ms", {})
            scale_rows.append(
                {
                    "Passages": tier.get("passage_count"),
                    "Sem Build (ms)": _fmt(bld.get("semantic"), 1),
                    "BM25 Build (ms)": _fmt(bld.get("bm25"), 1),
                    "Hybrid p50 (ms)": _fmt(lat.get("hybrid", {}).get("p50_latency_ms"), 2),
                    "Hybrid p95 (ms)": _fmt(lat.get("hybrid", {}).get("p95_latency_ms"), 2),
                    "BM25 p50 (ms)": _fmt(lat.get("bm25", {}).get("p50_latency_ms"), 2),
                }
            )
        st.table(scale_rows)

    # Individual query inspector
    inspections = comparative.get("query_inspection", [])
    if selected_cat != "All categories":
        inspections = [item for item in inspections if item.get("category") == selected_cat]
    if inspections:
        st.markdown("**Inspect individual benchmark query**")
        options = {f"{item['query_id']} [{item['category']}] — {item['query']}": item for item in inspections}
        chosen_label = st.selectbox("Benchmark query", options=list(options.keys()), key="bm_query_select")
        chosen = options[chosen_label]
        st.markdown("**Expected graded relevant passages**")
        rel_rows = [
            {
                "Passage ID": r.get("passage_id"),
                "Grade (0-3)": r.get("relevance"),
                "Excerpt": (r.get("text", "")[:180] + "...") if len(r.get("text", "")) > 180 else r.get("text", ""),
            }
            for r in chosen.get("relevant", [])
        ]
        st.table(rel_rows)

        method_choice = st.radio(
            "Inspect retrieved passages for method",
            options=["hybrid", "semantic", "bm25", "tfidf"],
            horizontal=True,
            key="bm_inspect_method",
        )
        hits = chosen.get("retrieved_at_primary_k", {}).get(method_choice, [])
        if hits:
            st.table(
                [
                    {
                        "Rank": h.get("rank"),
                        "Passage ID": h.get("passage_id"),
                        "Score": f"{float(h.get('score', 0.0)):.4f}",
                        "Excerpt": (h.get("excerpt", "")[:160] + "...")
                        if len(h.get("excerpt", "")) > 160
                        else h.get("excerpt", ""),
                    }
                    for h in hits
                ]
            )

    # Export buttons
    dl_left, dl_right = st.columns(2)
    with dl_left:
        st.download_button(
            "Export benchmark JSON",
            data=json.dumps(payload, indent=2),
            file_name="documind_benchmark_results.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl_right:
        st.download_button(
            "Export comparative CSV",
            data=_comparative_csv(comparative),
            file_name="documind_comparative_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )
