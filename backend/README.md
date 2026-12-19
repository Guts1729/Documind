# DocuMind Backend API

## Running locally

Run Uvicorn with a **single worker** (`--workers 1` or omit `--workers`):

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --workers 1
```

> [!IMPORTANT]
> Retrieval indexes (`FAISS`, `TF-IDF`, `BM25`) remain process-local in memory and are reconstructed on startup from persisted SQLite metadata (`DOCUMIND_DATABASE_PATH`) and PDF files (`DOCUMIND_DOCUMENTS_DIR`, default `<DOCUMIND_DATA_DIR>/documents`). Do **not** run multiple Uvicorn workers or multiple backend replicas until external shared index storage is introduced.

## Persistence, recovery, and health probes

- `PersistentCollectionStore` persists unexpired collections (`token_hash` only, never plaintext tokens), document metadata, and sliding TTL timestamps (`TTL_PERSIST_INTERVAL_SECONDS`) in SQLite, while storing PDFs on disk using generated UUID storage keys and atomic temp-file replacement.
- On startup, expired collections and orphaned `.tmp`/disk files are reconciled idempotently; missing or corrupted PDFs are quarantined (`status='quarantined'`), and retrieval indexes rebuild in the background using the shared `SentenceTransformer` model.
- `GET /api/v1/health/live` — immediate liveness probe (returns `200` during model loading and collection recovery; never triggers downloads).
- `GET /api/v1/health/ready` — readiness probe (`200` only when both `ModelManager` and `RecoveryManager` are ready; `503` while loading, recovering, or if either failed, surfacing `recovery_status`, `quarantined_documents`, and `failed_collections`).
- `POST /api/v1/health/retry` — operator recovery endpoint triggering `ModelManager.retry_loading()` and/or `RecoveryManager.retry()` without spawning duplicate concurrent workers. Alternatively, restart the backend (`docker compose restart backend`).
- **Correlation IDs**: Every request receives or validates an `X-Request-ID` header, attaches it to structured logs (`[req=<id>]`), and returns it in `X-Request-ID` and error JSON (`request_id`).
- **Log hygiene**: Logs record route, status, `duration_ms`, `collection_id`, and item counts; collection tokens, query strings, and PDF text are never logged.

## Security and resource limits

- Collection routes require the `X-Collection-Token` header verified via constant-time `hmac.compare_digest` against the SHA-256 `token_hash`.
- Enforced defaults (configurable via `.env` / environment): `MAX_UPLOAD_MB=20`, `MAX_UPLOAD_FILES=20`, `MAX_PDF_PAGES=500`, `MAX_DOCUMENTS_PER_COLLECTION=50`, `MAX_COLLECTION_BYTES=104857600` (100 MiB), `MAX_JSON_BODY_BYTES=1048576` (1 MiB), `MAX_COLLECTIONS=100`, `COLLECTION_TTL_SECONDS=3600`.
- CORS middleware is disabled unless `CORS_ORIGINS` is explicitly configured.

## Endpoints (`API_PREFIX`, default `/api/v1`)

- `GET /health/live` — liveness probe
- `GET /health/ready` — model readiness probe
- `POST /health/retry` — operator-triggered retry of `ModelManager.retry_loading()` after a failed initialization
- `POST /collections` — creates an isolated collection and returns `collection_id` and one-time `collection_token`
- `GET /collections/{collection_id}` — collection metadata (requires `X-Collection-Token`)
- `DELETE /collections/{collection_id}` — deletes a collection (requires `X-Collection-Token`)
- `POST /collections/{collection_id}/documents` — uploads one or more PDFs (requires `X-Collection-Token`)
- `GET /collections/{collection_id}/documents` — lists indexed documents (requires `X-Collection-Token`)
- `DELETE /collections/{collection_id}/documents/{document_id}` — deletes one document and rebuilds indexes (requires `X-Collection-Token`)
- `GET /collections/{collection_id}/documents/{document_id}/download` — downloads original PDF bytes (requires `X-Collection-Token`)
- `GET /collections/{collection_id}/documents/{document_id}/preview/{page_number}` — renders highlighted PNG page preview (requires `X-Collection-Token`)
- `POST /collections/{collection_id}/search` — executes `hybrid` (default), `semantic`, `bm25`, and/or `tfidf` retrieval (requires `X-Collection-Token`)
- `POST /collections/{collection_id}/evaluate` — evaluates Precision@K, Recall@K, MRR, and nDCG@K (requires `X-Collection-Token`)
