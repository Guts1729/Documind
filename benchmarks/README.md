# DocuMind Retrieval Benchmarks (Phase 6)

Reproducible offline evaluation, ablation, and scalability benchmarking for DocuMind's four retrieval modes (`semantic`, `bm25`, `tfidf`, `hybrid`).

## Layout

- `dataset/` — Versioned benchmark corpus and independent ground-truth labels:
  - `manifest.json`: dataset version, seed (`42`), provenance statement, `0–3` relevance rubric, and 8 query categories.
  - `documents.json`: 20 manually authored technical documents (`105` passages) with deterministic `file_name:page_number:chunk_index` passage IDs.
  - `queries.json`: 52 evaluation queries across `technical_definition`, `acronym_expansion`, `exact_terminology`, `long_explanatory`, `conceptual_semantic`, `related_concept`, `numerical_fact`, and `multi_passage_synthesis`.
- `validation.py` — Schema, referential integrity, and deterministic passage-ID checks.
- `runner.py` — Comparative (`K=3, 5, 10`) and component ablation evaluators (`Semantic`, `BM25`, `TF-IDF`, `Hybrid RRF +/- definition_aware`, and `rrf_k` sweep).
- `scalability.py` — Deterministic synthetic corpus generator and cold-vs-warm index-build / latency / memory sweep (`100`, `1,000`, `5,000` passages).
- `run_benchmark.py` — Standalone CLI outputting JSON, CSVs, and Markdown summaries.
- `results/` — Generated machine-readable artifacts (`latest_benchmark.json`, `comparative_metrics.csv`, `category_metrics.csv`, `ablation_metrics.csv`, `scalability_metrics.csv`).
- `reports/` — Generated Markdown summary (`latest_benchmark_report.md`).

All benchmark inputs and outputs stay cleanly separated from runtime persistent storage (`DOCUMIND_DATA_DIR`, default `data/`).

## Running the Benchmark

### Offline deterministic smoke/CI run (Fake Embedder)

```powershell
python -m benchmarks.run_benchmark --fake-embedder --iterations 2 --scalability-sizes 100 500
```

Outputs clearly tag `"is_real_model": false` in `environment`.

### Real embedding model run (`sentence-transformers/all-MiniLM-L6-v2`)

Inside the Docker environment using the cached `documind_model-cache` volume (or locally once `sentence-transformers` is installed):

```powershell
docker run --rm `
  -v ${PWD}:/work `
  -v documind_model-cache:/models `
  -w /work `
  -e PYTHONPATH=/work `
  -e HF_HOME=/models `
  -e MODEL_CACHE_DIR=/models `
  -e HF_HUB_OFFLINE=1 `
  documind-backend `
  python -m benchmarks.run_benchmark --iterations 3 --scalability-sizes 100 1000 5000 --scalability-iterations 3
```
