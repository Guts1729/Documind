# DocuMind Phase 6 Benchmark Summary

- **Generated (UTC)**: `2026-12-17T18:34:06.155626+00:00`
- **Dataset**: `documind-phase6-benchmark` v`1.0.0` (20 docs, 105 passages, 52 queries)
- **Embedder**: `sentence-transformers/all-MiniLM-L6-v2` (`is_real_model=True`, `model_load_ms=253.22`)
- **Environment**: `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.41`, Python `3.11.18`, CPUs `16`
- **Retrieval defaults**: `k1=1.5`, `b=0.75`, `rrf_k=60`, `iterations=3`

## Comparative Results

### K = 3

| Method | Precision@K | Recall@K | MRR | nDCG@K | MAP@K | Hit Rate@K | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| semantic | 0.429 | 0.798 | 0.904 | 0.829 | 0.756 | 0.962 | 292.41 | 351.83 |
| bm25 | 0.346 | 0.663 | 0.827 | 0.705 | 0.602 | 0.904 | 0.20 | 0.29 |
| tfidf | 0.365 | 0.686 | 0.792 | 0.700 | 0.590 | 0.904 | 0.88 | 0.96 |
| hybrid | 0.410 | 0.772 | 0.888 | 0.792 | 0.704 | 0.942 | 735.58 | 801.55 |

### K = 5

| Method | Precision@K | Recall@K | MRR | nDCG@K | MAP@K | Hit Rate@K | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| semantic | 0.292 | 0.865 | 0.913 | 0.857 | 0.784 | 1.000 | 311.19 | 378.99 |
| bm25 | 0.242 | 0.747 | 0.831 | 0.743 | 0.637 | 0.923 | 0.19 | 0.32 |
| tfidf | 0.238 | 0.747 | 0.800 | 0.726 | 0.611 | 0.942 | 0.89 | 1.06 |
| hybrid | 0.288 | 0.865 | 0.892 | 0.830 | 0.748 | 0.962 | 772.55 | 852.18 |

### K = 10

| Method | Precision@K | Recall@K | MRR | nDCG@K | MAP@K | Hit Rate@K | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| semantic | 0.167 | 0.955 | 0.913 | 0.884 | 0.812 | 1.000 | 516.73 | 573.71 |
| bm25 | 0.142 | 0.849 | 0.838 | 0.778 | 0.662 | 0.981 | 0.20 | 0.28 |
| tfidf | 0.135 | 0.811 | 0.805 | 0.747 | 0.628 | 0.981 | 0.94 | 1.17 |
| hybrid | 0.158 | 0.917 | 0.898 | 0.846 | 0.761 | 1.000 | 762.49 | 846.55 |

## Category Breakdown (K = 5)

| Category | Queries | Semantic nDCG | BM25 nDCG | TF-IDF nDCG | Hybrid nDCG | Semantic MRR | BM25 MRR | Hybrid MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| technical_definition | 7 | 0.937 | 0.849 | 0.849 | 0.885 | 1.000 | 1.000 | 1.000 |
| acronym_expansion | 6 | 1.000 | 0.481 | 0.535 | 0.794 | 1.000 | 0.367 | 0.722 |
| exact_terminology | 7 | 1.000 | 0.959 | 0.838 | 0.992 | 1.000 | 1.000 | 1.000 |
| long_explanatory | 6 | 0.971 | 0.881 | 0.890 | 0.908 | 1.000 | 1.000 | 1.000 |
| conceptual_semantic | 7 | 0.793 | 0.807 | 0.807 | 0.904 | 1.000 | 1.000 | 1.000 |
| related_concept | 6 | 0.773 | 0.720 | 0.717 | 0.864 | 0.806 | 0.833 | 0.889 |
| numerical_fact | 6 | 0.938 | 0.938 | 0.938 | 0.938 | 0.917 | 0.917 | 0.917 |
| multi_passage_synthesis | 7 | 0.478 | 0.312 | 0.256 | 0.379 | 0.588 | 0.500 | 0.600 |

## Ablation Study (K = 5)

| Variant | Precision@K | Recall@K | MRR | nDCG@K | Def MRR | Def nDCG | Concept nDCG |
|---|---:|---:|---:|---:|---:|---:|---:|
| Semantic alone (definition_aware=False) | 0.292 | 0.865 | 0.913 | 0.857 | 1.000 | 0.937 | 0.793 |
| Semantic alone (definition_aware=True) | 0.292 | 0.865 | 0.913 | 0.857 | 1.000 | 0.937 | 0.793 |
| BM25 alone | 0.242 | 0.747 | 0.831 | 0.743 | 1.000 | 0.849 | 0.807 |
| TF-IDF alone | 0.238 | 0.747 | 0.800 | 0.726 | 1.000 | 0.849 | 0.807 |
| Hybrid RRF (definition_aware=False, rrf_k=60) | 0.288 | 0.865 | 0.872 | 0.816 | 1.000 | 0.885 | 0.904 |
| Hybrid RRF + definition-aware (rrf_k=60, default) | 0.288 | 0.865 | 0.892 | 0.830 | 1.000 | 0.885 | 0.904 |

## Scalability & Latency (K = 5, iterations = 3)

| Passages | Sem Build (ms) | BM25 Build (ms) | Peak Traced (MiB) | Sem p50/p95 (ms) | BM25 p50/p95 (ms) | TF-IDF p50/p95 (ms) | Hybrid p50/p95 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 469.3 | 4.9 | 0.52 | 216.40 / 241.38 | 0.12 / 0.23 | 0.87 / 0.99 | 492.07 / 552.08 |
| 1000 | 4389.6 | 53.2 | 4.24 | 206.75 / 469.09 | 0.81 / 1.60 | 1.23 / 1.41 | 534.33 / 644.05 |
| 5000 | 23346.7 | 310.7 | 20.10 | 245.25 / 533.46 | 4.76 / 6.56 | 2.88 / 3.28 | 667.11 / 1027.01 |
