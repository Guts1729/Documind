# DocuMind

A PDF search and document retrieval app built with FastAPI and Streamlit. Upload PDFs, search across them with semantic, lexical (TF-IDF / BM25), or hybrid (RRF) retrieval, highlight matching statements directly on the source page, and evaluate results.

> Extractive retrieval only — DocuMind finds and highlights passages from your uploaded PDFs instead of generating answers with an LLM.

## Features

- **PDF ingestion:** Extracts page-aware text with PyMuPDF and splits it into overlapping chunks (with two-column layout handling).
- **Multiple retrieval modes:** Semantic search (Sentence Transformers + FAISS), TF-IDF, BM25 (`rank-bm25`), and hybrid Reciprocal Rank Fusion (RRF) with definition-aware ranking for short/definition queries.
- **Page preview & download:** Shows the matched excerpt alongside the source filename/page, with highlighted PDF page previews and downloads.
- **Persistent collections:** Stores collection metadata and hashed tokens in SQLite, PDFs on disk, and rebuilds retrieval indexes automatically on startup.
- **Evaluation & benchmarks:** Precision@K, Recall@K, MRR, nDCG@K, MAP@K, and Hit Rate@K, plus a reproducible 52-query benchmark suite under `benchmarks/`.

## Tech Stack

- **Backend:** Python, FastAPI, SQLite, PyMuPDF, Sentence Transformers, FAISS, scikit-learn, `rank-bm25`
- **Frontend:** Streamlit
- **Deployment:** Docker & Docker Compose

## Quick Start

### With Docker Compose

```powershell
docker compose up --build -d
```

- Frontend: `http://localhost:8501`
- Backend API: `http://localhost:8000` (`/api/v1/health/live`, `/api/v1/health/ready`)

Stop containers (keeps saved collections and cached model weights):

```powershell
docker compose down
```

### Local Development

Start the backend (single worker — indexes are held in memory):

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

In a second terminal, start the frontend:

```powershell
streamlit run app.py
```

Copy `.env.example` to `.env` if you want to override defaults like `MODEL_NAME`, upload limits, or storage paths.

## Testing & Benchmarks

Run the unit test suite:

```powershell
python -m unittest discover -s tests -v
```

Run the retrieval benchmark suite:

```powershell
python -m benchmarks.run_benchmark
```

See [benchmarks/README.md](benchmarks/README.md) and [docs/PHASE6_BENCHMARK_REPORT.md](docs/PHASE6_BENCHMARK_REPORT.md) for benchmark methodology and results.

## Notes & Limitations

- Always run the backend with `--workers 1` because FAISS, TF-IDF, and BM25 indexes are process-local in memory (rebuilt from SQLite and disk on restart).
- Extracts embedded text only — scanned PDFs require OCR before uploading.
- Complex tables or multi-column layouts can still affect reading order and chunking.
