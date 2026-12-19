# DocuMind

DocuMind searches uploaded PDFs using embeddings and TF-IDF. It reranks candidate passages by their closest sentence, with a smaller contribution from exact term overlap. Results show the statement, relevant fields when available, and the source filename and page. A TF-IDF baseline and an evaluation panel let you compare retrieval methods.

## Run with Docker Compose

1. Copy `.env.example` to `.env` (optional; defaults apply if omitted).
2. Build and start both services:

```powershell
docker compose up --build -d
```

3. Open `http://localhost:8501`, upload one or more text-based PDFs, and choose **Index PDFs**.
4. The FastAPI backend (`http://localhost:8000`) loads the embedding model in the background so `/api/v1/health/live` stays healthy while weights download into the persistent `model-cache` volume (`/models`). `GET /api/v1/health/ready` returns `200` once the model is ready (`503` while loading).

Useful Compose commands:

- **Stop services** (preserves the `model-cache` volume): `docker compose down`
- **Rebuild images after code changes**: `docker compose up --build -d`
- **Inspect logs**: `docker compose logs -f backend` or `docker compose logs -f frontend`

## Run locally without Docker

Start the FastAPI backend in one terminal with a **single worker**:

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Start the Streamlit frontend in a second terminal:

```powershell
streamlit run app.py
```

By default the frontend connects to `BACKEND_URL=http://localhost:8000` (inside Docker Compose, `frontend` overrides this to `http://backend:8000`).

> [!IMPORTANT]
> **Single-worker & persistent collection recovery**: Collections, SHA-256 token hashes, and uploaded PDFs persist across restarts in SQLite (`DOCUMIND_DATABASE_PATH`) and disk (`DOCUMIND_DOCUMENTS_DIR`), backed in Docker by the named `documind-data` volume (`/data`), while `model-cache` (`/models`) persists weights. Because FAISS/TF-IDF/BM25 indexes remain process-local in memory and are rebuilt on startup recovery, always run the backend with `--workers 1`. Restarting the backend triggers background index recovery while `/api/v1/health/live` stays `200` and `/api/v1/health/ready` returns `503` until model loading and recovery complete.

## Usage notes

5. Open **Appearance** in the sidebar. **Mode** (System, Light, Dark) and **Theme** are together. Changing mode resets to Paper for light or Midnight for dark; optionally choose another theme for that mode. System follows your device setting. The current mode/theme are kept in the page URL. You no longer need Streamlit’s separate settings menu. Statements use yellow markers in light mode and purple markers in dark mode.

Open **Inspect the original PDF page**, select a result, and enable **Show PDF page**. The preview highlights the located statement when the PDF text can be matched exactly. **Download source PDF** returns the original upload.

An optional labeled-query JSON file can be entered in the evaluation panel. Each item has a `query` and a list of relevant `file` values, optionally with a `page`:

```json
[
  {"query": "What is the refund window?", "relevant": [{"file": "policy.pdf", "page": 4}]},
  {"query": "How are access tokens renewed?", "relevant": [{"file": "engineering.pdf"}]}
]
```

For page labels, a result is relevant only when both filename and page match. A filename-only label counts as one target and supersedes page labels for that file. Repeated chunks from the same target count once. Precision@k, Recall@k, and MRR describe the supplied labels and corpus.

## Architecture

```mermaid
flowchart LR
  U[Streamlit Frontend :8501] -->|HTTP + X-Collection-Token| API[FastAPI Backend :8000]
  API --> P[PyMuPDF page extraction]
  P --> C[Sentence-aware chunking]
  C --> E[Sentence Transformer embeddings]
  E --> F[(FAISS + TF-IDF in-memory collection)]
  Q[Search query] --> API
  F --> S[Question-to-sentence reranking]
  S --> U
```

## Search behavior

- PDFs are limited to 20 MB each and 500 pages each. Basic validation checks the PDF signature and rejects encrypted, empty, or unreadable files.
- Extraction detects common two-column layouts and reads each column in order. Overlapping word windows preserve source page numbers and line breaks. Complex layouts and tables can still disrupt reading order.
- `sentence-transformers/all-MiniLM-L6-v2` is the default model. Set `MODEL_NAME` to use another compatible sentence-transformers model.
- Semantic retrieval combines FAISS candidates with TF-IDF candidates. The reranker considers sentence similarity, passage similarity, term overlap, and definition evidence for study questions such as “What is a heuristic?”, “define heuristics”, “meaning of entropy”, and “What does DMB stand for?” A short term alone is also treated as a study lookup. Definitions are recalled across the collection even when their containing paragraph misses the initial semantic candidate list. Plain mentions such as “the heuristic is discussed in Table 2” do not receive the definition bonus Repeated copies of the same evidence on one page appear once.
- The highlighted statement combines sentence-to-question semantic similarity with definition evidence where appropriate. Wrapped PDF lines are joined before sentence ranking to keep explanations intact. It is an extractive match, not a generated answer; verify it in the cited source page. Labeled fields are shown only when their text can be parsed from extracted PDF lines; complex tables and scanned pages may not yield usable fields.
- Uploaded passages and vectors live in the current Streamlit browser session. Reloading the app starts a new session; uploaded files are not kept in durable storage.

## Learning searches and verification

Try a term, "What is ...?", "Define ...", or "What does ... mean?". A definition can rank ahead of a passage that merely repeats the term. General how/why questions still use semantic ranking. The default MiniLM model and the resume's Sentence Transformers / FAISS / TF-IDF architecture are retained; this update improves retrieval and reranking rather than adding an external chatbot or paid model. No retriever can guarantee the correct definition for every subject, especially if the PDF does not contain it. Scores are ranking values, not confidence probabilities.

From this directory, run `python -m unittest discover -s tests -v`. To include the real embedding checks in an already-running Docker container:

```powershell
docker compose exec -e DOCUMIND_TEST_MODEL=sentence-transformers/all-MiniLM-L6-v2 documind python -m unittest discover -s tests -v
```

The model must already be cached (or downloadable). Tests cover regular and plural terms, acronym expansion, PDF line breaks, misleading mentions, and semantic paraphrases. The combined appearance panel uses Streamlit's supported v2 component API to read the device's color scheme; Streamlit 1.67 or newer is required.

## Limits, security, and troubleshooting

- **Persistent collections & recovery**: Unexpired collections, hashed `X-Collection-Token` credentials, document metadata (SQLite), and uploaded PDFs (stored under generated internal UUID filenames) survive backend restarts in `DOCUMIND_DATA_DIR` (`documind-data` volume in Docker). On startup, expired collections and orphaned temp/disk files are cleaned idempotently, missing/corrupt PDFs are quarantined (`status='quarantined'`), and retrieval indexes rebuild in the background while keeping `--workers 1`.
- **Resource limits**: Defaults enforce `MAX_UPLOAD_MB=20`, `MAX_UPLOAD_FILES=20`, `MAX_PDF_PAGES=500`, `MAX_DOCUMENTS_PER_COLLECTION=50`, `MAX_COLLECTION_BYTES=104857600`, `MAX_JSON_BODY_BYTES=1048576`, `MAX_COLLECTIONS=100`, and `COLLECTION_TTL_SECONDS=3600` (sliding TTL SQLite updates throttled by `TTL_PERSIST_INTERVAL_SECONDS=30`).
- **Configuration**: Copy `.env.example` to `.env` for local overrides (`MODEL_NAME`, `MODEL_CACHE_DIR`, `DOCUMIND_DATA_DIR`, `DOCUMIND_DATABASE_PATH`, `DOCUMIND_DOCUMENTS_DIR`, `TTL_PERSIST_INTERVAL_SECONDS`, `BENCHMARK_RESULTS_PATH`, `BM25_K1`, `BM25_B`, `RRF_K`, `LOG_LEVEL`, `CORS_ORIGINS`, `BACKEND_URL`, `REQUEST_TIMEOUT_SECONDS`). Never commit `.env` or tokens; `.dockerignore` excludes `.env*` and `data/` from images.
- **Benchmarks (Phase 6)**: Run `python -m benchmarks.run_benchmark` (see `benchmarks/README.md` and `docs/PHASE6_BENCHMARK_REPORT.md`) to reproduce comparative (`Semantic`, `BM25`, `TF-IDF`, `Hybrid`), ablation, and scalability (`100`/`1,000`/`5,000` passage) benchmarks cleanly outside runtime storage. Pre-generated results can be inspected and exported in the UI's **Benchmark suite & performance analysis** expander via `GET /api/v1/benchmarks/latest`.
- **Health & troubleshooting**:
  - If the UI reports the backend is unavailable or timed out, verify `http://localhost:8000/api/v1/health/live` returns `200` and check `docker compose logs -f backend frontend`.
  - If search/upload returns `503 MODEL_NOT_READY`, `503 COLLECTION_RECOVERING`, or `503 COLLECTION_RECOVERY_FAILED`, check `GET /api/v1/health/ready` and backend logs (`[req=<id>]`) while weights download or persisted indexes rebuild. Note that downloading and previewing already-persisted PDFs work without waiting for model readiness. If initialization or recovery failed, an operator can trigger `POST http://localhost:8000/api/v1/health/retry` or run `docker compose restart backend`.
- **Extraction scope**: The app extracts embedded text and does not OCR scanned pages. Scanned PDFs need an OCR stage before indexing.
- **Chunking**: Chunking is intentionally simple and can split tables, code, or layouts in awkward places.
- **Access model**: Each browser session uses an isolated collection ID and header-only `X-Collection-Token` verified via constant-time SHA-256 comparison (never stored in plaintext).

## References

- [PyMuPDF text extraction](https://pymupdf.readthedocs.io/en/latest/recipes-text.html)
- [Sentence Transformers semantic search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [FAISS documentation](https://faiss.ai/)
- [Streamlit file uploader](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader)
