# DocuMind — Phase 6 Retrieval Evaluation, Benchmarking & Performance Report

## 1. Benchmark Methodology

This evaluation measures retrieval effectiveness, ranking sensitivity, ablation impact, and latency scaling across DocuMind's four implemented retrieval modes (`semantic`, `bm25`, `tfidf`, `hybrid`) under identical conditions:

- **Fixed corpus, queries, and judgments**: Every retrieval mode and ablation variant was executed against `documind-phase6-benchmark` (`v1.0.0`, `seed=42`).
- **Prebuilt collection indexes**: FAISS `IndexFlatIP`, scikit-learn `TfidfVectorizer` (`ngram_range=(1, 2)`, `stop_words="english"`, `max_features=50_000`), and `rank-bm25` `BM25Okapi` (`k1=1.5`, `b=0.75`) were built once per corpus prior to query timing.
- **Warm latency isolation**: Cold model initialization (`253.22 ms` from cached `documind_model-cache`) and index build times were measured separately from warm query retrieval. One unmeasured warmup query ran before each method's `iterations=3` timed sweep (`time.perf_counter()`).

---

## 2. Dataset & Relevance-Labeling Methodology

### Corpus Description & Provenance
- **Source & Provenance**: 100% manually authored synthetic technical corpus created specifically for Phase 6 evaluation (`labeling_method="author_time_independent_specification"`). No external scraped data was mixed in, and zero labels were generated from retriever outputs.
- **Corpus Size**: `20` documents (`doc-01` through `doc-20`), `105` passages, `52` evaluation queries across `8` categories:
  - `technical_definition`: `7` queries
  - `acronym_expansion`: `6` queries
  - `exact_terminology`: `7` queries
  - `long_explanatory`: `6` queries
  - `conceptual_semantic`: `7` queries
  - `related_concept`: `6` queries
  - `numerical_fact`: `6` queries
  - `multi_passage_synthesis`: `7` queries (each containing `2–3` complementary positive passages across documents)
- **Deterministic Passage Mapping**: Every passage carries a deterministic `passage_id` matching DocuMind's ingestion format (`<file_name>:<page_number>:<chunk_index>`). Multiple documents share multi-passage pages so evaluation separates passage-level targets from coarse page/document matches.
- **Intentional Hard Negatives**: Selected queries include explicit grade-`0` distractors (operational incident/audit snippets repeating acronyms or study terms without defining them).

### Graded Relevance Scale
- `0`: Not relevant (including keyword-overlapping distractors)
- `1`: Marginally relevant (tangential context or supporting detail)
- `2`: Relevant (answers a secondary clause or mechanism)
- `3`: Highly relevant (direct, complete primary evidence)

---

## 3. Evaluation Metrics & Edge-Case Definitions

Implemented in [core/evaluation.py](file:///D:/projects_new/documind/core/evaluation.py):

- **Precision@K**: `|FoundRelevantInTopK| / K` (deduplicated per target within top `K`).
- **Recall@K**: `|FoundRelevantInTopK| / |PositiveTargets|`.
- **MRR**: Reciprocal rank (`1 / rank`) of the first positive target retrieved in top `K`, else `0.0`.
- **nDCG@K**: Graded Discounted Cumulative Gain `sum(rel_i / log2(rank_i + 1))` divided by ideal DCG `sum(ideal_rel_j / log2(j + 1))` over the top `K` positive grades.
- **MAP@K (`map_at_k`)**: Truncated Average Precision `(sum_{hit r in 1..K} Precision@r) / min(|PositiveTargets|, K)` so queries with more than `K` relevant passages can still attain `1.0` when all top `K` slots are relevant hits.
- **Hit Rate@K (`hit_rate_at_k`)**: Binary `1.0` if at least one positive target appears in top `K`, else `0.0`.
- **Latency (`mean_latency_ms`, `p50_latency_ms`, `p95_latency_ms`)**: Summary statistics computed via linear-interpolated percentiles over per-query warm `perf_counter()` timings.
- **Zero-Relevance & Empty Conventions**: Empty label lists return `None` across all metrics and are excluded from macro-averages; non-empty label lists whose grades are all `0` return `0.0`.

---

## 4. Environment & Model Configuration

Measured on live cached model weights (`is_real_model=True`) inside the project Docker container:

- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (local cache, `model_load_ms=253.22 ms`)
- **Platform**: `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.41` (16 logical CPUs visible to container)
- **Python & Key Packages**: Python `3.11.18`, `numpy` `2.4.6`, `faiss-cpu` `1.16.1`, `scikit-learn` `1.9.1`, `rank-bm25` `0.2.2`, `sentence-transformers` `5.7.0`, `torch` `2.16.0+cpu`
- **Retrieval Settings**: `BM25_K1=1.5`, `BM25_B=0.75`, `RRF_K=60`, `iterations=3`, `seed=42`
- **Corpus Index Build Latency (105 passages)**: Semantic (`636.29 ms`), TF-IDF (`11.55 ms`), BM25 (`1.86 ms`).

---

## 5. Comparative Benchmark Results

Machine-readable source: [comparative_metrics.csv](file:///D:/projects_new/documind/benchmarks/results/comparative_metrics.csv) and [latest_benchmark.json](file:///D:/projects_new/documind/benchmarks/results/latest_benchmark.json).

### K = 3

| Method | Precision@3 | Recall@3 | MRR | nDCG@3 | MAP@3 | Hit Rate@3 | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Semantic | 0.429 | 0.798 | 0.904 | 0.829 | 0.756 | 0.962 | 293.55 | 292.41 | 351.83 |
| BM25 | 0.346 | 0.663 | 0.827 | 0.705 | 0.602 | 0.904 | 0.19 | 0.20 | 0.29 |
| TF-IDF | 0.365 | 0.686 | 0.792 | 0.700 | 0.590 | 0.904 | 0.89 | 0.88 | 0.96 |
| Hybrid | 0.410 | 0.772 | 0.888 | 0.792 | 0.704 | 0.942 | 746.06 | 735.58 | 801.55 |

### K = 5

| Method | Precision@5 | Recall@5 | MRR | nDCG@5 | MAP@5 | Hit Rate@5 | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Semantic | 0.292 | 0.865 | 0.913 | 0.857 | 0.784 | 1.000 | 312.79 | 311.19 | 378.99 |
| BM25 | 0.242 | 0.747 | 0.831 | 0.743 | 0.637 | 0.923 | 0.19 | 0.19 | 0.32 |
| TF-IDF | 0.238 | 0.747 | 0.800 | 0.726 | 0.611 | 0.942 | 0.91 | 0.89 | 1.06 |
| Hybrid | 0.288 | 0.865 | 0.892 | 0.830 | 0.748 | 0.962 | 781.38 | 772.55 | 852.18 |

**Run-to-run latency spread across `3` iterations (`K=5`)**:
- Semantic per-iteration mean ranged from `310.60 ms` to `314.50 ms` (`3.90 ms` spread).
- Hybrid per-iteration mean ranged from `771.72 ms` to `792.62 ms` (`20.91 ms` spread).
- Ranking effectiveness metrics (`Precision@K`, `Recall@K`, `MRR`, `nDCG@K`, `MAP@K`, `Hit Rate@K`) showed zero variance across repeated deterministic runs.

### K = 10

| Method | Precision@10 | Recall@10 | MRR | nDCG@10 | MAP@10 | Hit Rate@10 | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Semantic | 0.167 | 0.955 | 0.913 | 0.884 | 0.812 | 1.000 | 495.62 | 516.73 | 573.71 |
| BM25 | 0.142 | 0.849 | 0.838 | 0.778 | 0.662 | 0.981 | 0.19 | 0.20 | 0.28 |
| TF-IDF | 0.135 | 0.811 | 0.805 | 0.747 | 0.628 | 0.981 | 0.98 | 0.94 | 1.17 |
| Hybrid | 0.158 | 0.917 | 0.898 | 0.846 | 0.761 | 1.000 | 782.88 | 762.49 | 846.55 |

---

## 6. Query-Category Breakdown (`K = 5`)

| Category | Queries | Semantic nDCG@5 | BM25 nDCG@5 | TF-IDF nDCG@5 | Hybrid nDCG@5 | Semantic MRR | BM25 MRR | Hybrid MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `technical_definition` | 7 | 0.937 | 0.849 | 0.849 | 0.885 | 1.000 | 1.000 | 1.000 |
| `acronym_expansion` | 6 | 1.000 | 0.481 | 0.535 | 0.794 | 1.000 | 0.367 | 0.722 |
| `exact_terminology` | 7 | 1.000 | 0.959 | 0.838 | 0.992 | 1.000 | 1.000 | 1.000 |
| `long_explanatory` | 6 | 0.971 | 0.881 | 0.890 | 0.908 | 1.000 | 1.000 | 1.000 |
| `conceptual_semantic` | 7 | 0.793 | 0.807 | 0.807 | 0.904 | 1.000 | 1.000 | 1.000 |
| `related_concept` | 6 | 0.773 | 0.720 | 0.717 | 0.864 | 0.806 | 0.833 | 0.889 |
| `numerical_fact` | 6 | 0.938 | 0.938 | 0.938 | 0.938 | 0.917 | 0.917 | 0.917 |
| `multi_passage_synthesis` | 7 | 0.478 | 0.312 | 0.256 | 0.379 | 0.588 | 0.500 | 0.600 |

### Answering Key Diagnostic Questions
1. **Does hybrid always outperform individual methods?** **No — results are mixed by category.** On overall macro-averages (`nDCG@5 = 0.830` vs. Semantic `0.857`, `MRR = 0.892` vs. `0.913`), Semantic alone scored slightly higher because `semantic_search()` already performs lexical TF-IDF candidate injection (`0.10` weight) plus sentence-level reranking and definition boosting. Adding raw rank-based BM25 hits pulled short acronym distractors upward in `acronym_expansion` (`0.794` vs. `1.000`).
2. **Where does hybrid outperform individual retrievers?** Hybrid achieved the **highest `nDCG@5` on `conceptual_semantic` (`0.904` vs. `0.793`) and `related_concept` (`0.864` vs. `0.773`)**, and highest `MRR` on `multi_passage_synthesis` (`0.600`) and `related_concept` (`0.889`). In those categories, BM25 and Semantic candidate lists reinforced the truly relevant multi-concept passages over isolated high-cosine distractor sentences.
3. **Does BM25 outperform TF-IDF?** Yes overall (`MRR 0.831` vs. `0.800`, `nDCG@5 0.743` vs. `0.726`, `MAP@5 0.637` vs. `0.611`) and substantially on `exact_terminology` (`nDCG@5 0.959` vs. `0.838`, e.g., code identifiers such as `ERR_QUORUM_STALE` and `SQLSTATE 40001`), while also running **~4.7x faster** (`0.19 ms` vs. `0.89 ms` p50). Conversely, TF-IDF edged out BM25 slightly on `acronym_expansion` (`0.535` vs. `0.481`) due to sublinear TF length normalization differences on short distractor logs.
4. **Where do all methods struggle?** `multi_passage_synthesis` (`nDCG@5` `0.256–0.478`) remains the hardest category because single-query top-5 retrieval struggles to gather all `2–3` distinct evidence passages across heterogeneous subtopics without query decomposition.

---

## 7. Ablation Study (`K = 5`)

Machine-readable source: [ablation_metrics.csv](file:///D:/projects_new/documind/benchmarks/results/ablation_metrics.csv).

| Variant | Precision@5 | Recall@5 | MRR | nDCG@5 | MAP@5 | Def MRR | Def nDCG@5 | Acronym MRR | Acronym nDCG@5 | Concept nDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Semantic (`definition_aware=False`) | 0.292 | 0.865 | 0.913 | 0.857 | 0.784 | 1.000 | 0.937 | 1.000 | 1.000 | 0.793 |
| Semantic (`definition_aware=True`) | 0.292 | 0.865 | 0.913 | 0.857 | 0.784 | 1.000 | 0.937 | 1.000 | 1.000 | 0.793 |
| BM25 alone | 0.242 | 0.747 | 0.831 | 0.743 | 0.637 | 1.000 | 0.849 | 0.367 | 0.481 | 0.807 |
| TF-IDF alone | 0.238 | 0.747 | 0.800 | 0.726 | 0.611 | 1.000 | 0.849 | 0.381 | 0.535 | 0.807 |
| Hybrid RRF (`definition_aware=False`, `rrf_k=60`) | 0.288 | 0.865 | 0.872 | 0.816 | 0.729 | 1.000 | 0.885 | 0.556 | 0.671 | 0.904 |
| Hybrid RRF + definition-aware (`rrf_k=60`) | 0.288 | 0.865 | 0.892 | 0.830 | 0.748 | 1.000 | 0.885 | 0.722 | 0.794 | 0.904 |

### Secondary `RRF_K` Sensitivity Sweep (`Hybrid`, `K=5`)
- `rrf_k = 20`: `MRR = 0.8917`, `nDCG@5 = 0.8306`, `MAP@5 = 0.7489`
- `rrf_k = 60` (current default): `MRR = 0.8917`, `nDCG@5 = 0.8297`, `MAP@5 = 0.7480`
- `rrf_k = 100`: `MRR = 0.8917`, `nDCG@5 = 0.8297`, `MAP@5 = 0.7480`

### Ablation Takeaways
- **Definition-aware adjustment measurably rescues Hybrid on study/acronym queries without hurting conceptual queries**: Turning on `definition_aware=True` in Hybrid boosted overall `MRR` (`0.872 -> 0.892`), `nDCG@5` (`0.816 -> 0.830`), and `MAP@5` (`0.729 -> 0.748`), driven cleanly by `acronym_expansion` (`MRR 0.556 -> 0.722`, `nDCG@5 0.671 -> 0.794`) while leaving `conceptual_semantic` (`0.904`) completely unchanged.
- **Why `semantic_no_def` matched `semantic` on this corpus**: In `semantic_search()`, `study_term()` lexical expansion + `all-MiniLM-L6-v2` already ranked all primary definitions `#1` within the top `max(k*6, 40)` candidates at 105 passages; sentence-level definition injection matters more on larger/noisier multi-page corpora where buried definitions fall outside top-40 dense recall.
- **`rrf_k` insensitivity**: Variations across `rrf_k in {20, 60, 100}` changed `nDCG@5` by `< 0.001`, so keeping `RRF_K=60` remains well-justified.

---

## 8. Latency & Scalability Analysis (`seed = 42`, `K = 5`, `iterations = 3`)

Machine-readable source: [scalability_metrics.csv](file:///D:/projects_new/documind/benchmarks/results/scalability_metrics.csv).

| Passages | Sem Build (ms) | TF-IDF Build (ms) | BM25 Build (ms) | Traced Peak (MiB) | RSS After (MiB) | Sem p50 / p95 (ms) | BM25 p50 / p95 (ms) | TF-IDF p50 / p95 (ms) | Hybrid p50 / p95 (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 469.27 | 25.37 | 4.88 | 0.52 | 721.38 | 216.40 / 241.38 | 0.12 / 0.23 | 0.87 / 0.99 | 492.07 / 552.08 |
| 1,000 | 4,389.65 | 164.58 | 53.24 | 4.24 | 728.22 | 206.75 / 469.09 | 0.81 / 1.60 | 1.23 / 1.41 | 534.33 / 644.05 |
| 5,000 | 23,346.73 | 754.65 | 310.74 | 20.10 | 747.40 | 245.25 / 533.46 | 4.76 / 6.56 | 2.88 / 3.28 | 667.11 / 1,027.01 |

### Latency Bottleneck Diagnosis
1. **Index construction**: Dense embedding generation dominates startup/ingestion time linearly (`0.47 s` -> `4.39 s` -> `23.35 s` from `100` to `5,000` passages on CPU), whereas TF-IDF (`0.75 s`) and BM25 (`0.31 s`) remain lightweight even at `5,000` passages.
2. **Why `hybrid` latency is `~2.5x–2.7x` slower than `semantic` (`667 ms` vs `245 ms` p50 at 5,000 passages)**:
   `hybrid_search()` requests `candidate_k = min(max(k * 4, 20), N)` (`20` at `K=5`) from `semantic_search()`, which expands its FAISS candidate window to `min(max(candidate_k * 6, 40), N)` (`120` passages) and runs live `SentenceTransformer` sentence encoding across all sentences in those `120` passages. Because `semantic_search()` at `K=5` expands only `40` candidates, hybrid incurs roughly `2.5x–3x` more CPU sentence encodings per query even though RRF arithmetic itself takes `< 0.1 ms`.

---

## 9. Limitations

- **Corpus size & synthetic authorship**: `20` documents (`105` passages) and `52` queries cannot support formal statistical significance claims (`p`-values) and reflect synthetic technical prose rather than noisy OCR'd scans or 100-page real PDFs.
- **Local container hardware variance**: Latencies (`311 ms` semantic, `772 ms` hybrid p50) reflect single-process CPU execution inside WSL2 Docker (`16` logical CPUs) and do not represent GPU inference or multi-tenant production throughput.
- **Sentence encoder cost**: Measurements isolate single-query latency without concurrent HTTP load; tail `p95` (`1,027 ms` for hybrid at 5,000 passages) would amplify under concurrent requests on CPU-bound workers.

---

## 10. Observations & Recommended Future Improvements

1. **Decouple coarse FAISS retrieval from heavy sentence-level encoding inside `hybrid_search` (Future Phase Optimization)**: Currently `hybrid_search()` calls full sentence-reranking `semantic_search()` on `candidate_k=20`, triggering sentence encoding over ~120 passages. Using fast coarse cosine/RRF fusion first and running sentence reranking only on the final `~15–20` fused candidates would cut Hybrid latency from `~772 ms` to `< 150 ms` without changing top-K accuracy.
2. **Stronger acronym/mention filtering or weighted fusion for Hybrid**: Because BM25 ranks short keyword-stuffed distractors `#1` on acronym queries (`BM25 Acronym MRR = 0.367`), weighted RRF (e.g., weighting Semantic higher than BM25 on definition/acronym patterns, or precomputing sentence embeddings at ingestion) could eliminate the acronym regression seen relative to pure `semantic`.
3. **Optional cross-encoder reranking or query decomposition**: Adding an opt-in cross-encoder reranker over top-20 hybrid candidates in a future phase directly targets `multi_passage_synthesis` (`nDCG@5 = 0.379–0.478`) and borderline `related_concept` queries.
