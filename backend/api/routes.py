"""FastAPI route definitions for DocuMind."""
from __future__ import annotations

import json
from urllib.parse import quote
import re

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from backend.api.dependencies import (
    ModelManager,
    RecoveryManager,
    get_app_settings,
    get_collection_store,
    get_collection_token,
    get_document_service,
    get_evaluation_service,
    get_ingestion_service,
    get_model_manager,
    get_recovery_manager,
    get_retrieval_service,
)
from backend.api.errors import PayloadTooLargeError
from backend.api.schemas import (
    CollectionCreateResponse,
    CollectionSummaryResponse,
    DocumentDeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    EvaluateRequest,
    EvaluateResponse,
    EvaluationSummarySchema,
    IngestDocumentsResponse,
    IngestErrorItem,
    LivenessResponse,
    ModelRetryResponse,
    ReadinessResponse,
    RelevantFieldSchema,
    SearchHitSchema,
    SearchRequest,
    SearchResponse,
)
from backend.config import Settings
from backend.services.evaluation import EvaluationService
from backend.services.ingestion import IngestionService, UploadedFileData
from backend.services.retrieval import RetrievalService
from backend.store.memory import DocumentRecord, InMemoryCollectionStore


router = APIRouter()

_UPLOAD_READ_CHUNK_BYTES = 64 * 1024


def _to_document_info(doc: DocumentRecord) -> DocumentInfo:
    passage_count = (
        len(doc.passages)
        if doc.passages
        else (doc.persisted_passage_count if doc.persisted_passage_count is not None else 0)
    )
    return DocumentInfo(
        document_id=doc.document_id,
        file_name=doc.file_name,
        original_name=doc.original_name,
        page_count=doc.page_count,
        size_bytes=doc.size_bytes,
        passage_count=passage_count,
        created_at=doc.created_at,
    )


async def _read_bounded_upload(
    upload: UploadFile,
    *,
    max_file_bytes: int,
    max_upload_mb: int,
    remaining_request_bytes: int,
) -> bytes:
    if upload.size is not None and upload.size > max_file_bytes:
        raise PayloadTooLargeError(f"Uploaded file exceeds the {max_upload_mb} MB limit.")
    chunks: list[bytes] = []
    file_bytes = 0
    while True:
        chunk = await upload.read(_UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        file_bytes += len(chunk)
        if file_bytes > max_file_bytes:
            raise PayloadTooLargeError(f"Uploaded file exceeds the {max_upload_mb} MB limit.")
        if file_bytes > remaining_request_bytes:
            raise PayloadTooLargeError("Total upload batch size exceeds the allowed request limit.")
        chunks.append(chunk)
    return b"".join(chunks)


@router.get("/health/live", response_model=LivenessResponse, tags=["health"])
async def liveness() -> LivenessResponse:
    return LivenessResponse(status="live")


@router.get("/health/ready", response_model=ReadinessResponse, tags=["health"])
async def readiness(
    model_manager: ModelManager = Depends(get_model_manager),
    recovery_manager: RecoveryManager = Depends(get_recovery_manager),
) -> Response:
    model_ready = model_manager.is_ready
    recovery_ready = recovery_manager.is_ready
    ready = model_ready and recovery_ready
    detail = model_manager.status_detail or recovery_manager.status_detail
    report = recovery_manager.report
    payload = ReadinessResponse(
        status="ready" if ready else "not_ready",
        model_name=model_manager.model_name,
        model_loaded=model_ready,
        detail=detail,
        recovery_status=recovery_manager.status,
        recovered_collections=report.recovered_collections,
        quarantined_documents=report.quarantined_documents,
        failed_collections=report.failed_collections,
    )
    return JSONResponse(
        status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload.model_dump(),
    )


@router.post("/health/retry", response_model=ModelRetryResponse, tags=["health"])
async def retry_model_load(
    model_manager: ModelManager = Depends(get_model_manager),
    recovery_manager: RecoveryManager = Depends(get_recovery_manager),
) -> Response:
    model_started = model_manager.retry_loading()
    recovery_started = recovery_manager.retry()
    started = model_started or recovery_started
    model_ready = model_manager.is_ready
    ready = model_ready and recovery_manager.is_ready
    report = recovery_manager.report
    payload = ModelRetryResponse(
        retry_started=started,
        status="ready" if ready else "not_ready",
        model_name=model_manager.model_name,
        model_loaded=model_ready,
        detail=model_manager.status_detail or recovery_manager.status_detail,
        recovery_status=recovery_manager.status,
        recovered_collections=report.recovered_collections,
        quarantined_documents=report.quarantined_documents,
        failed_collections=report.failed_collections,
    )
    status_code = status.HTTP_200_OK if ready else status.HTTP_202_ACCEPTED
    return JSONResponse(status_code=status_code, content=payload.model_dump())


@router.post(
    "/collections",
    response_model=CollectionCreateResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["collections"],
)
def create_collection(
    store: InMemoryCollectionStore = Depends(get_collection_store),
) -> CollectionCreateResponse:
    state, token = store.create_collection()
    return CollectionCreateResponse(
        collection_id=state.collection_id,
        collection_token=token,
        created_at=state.created_at,
    )


@router.get(
    "/collections/{collection_id}",
    response_model=CollectionSummaryResponse,
    tags=["collections"],
)
def get_collection(
    collection_id: str,
    token: str = Depends(get_collection_token),
    store: InMemoryCollectionStore = Depends(get_collection_store),
) -> CollectionSummaryResponse:
    state = store.get_collection(collection_id, token)
    with state.lock:
        docs = [_to_document_info(doc) for doc in state.documents.values()]
        return CollectionSummaryResponse(
            collection_id=state.collection_id,
            document_count=state.document_count,
            passage_count=state.passage_count or sum(doc.passage_count for doc in docs),
            total_bytes=state.total_bytes,
            documents=docs,
        )


@router.delete(
    "/collections/{collection_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["collections"],
)
def delete_collection(
    collection_id: str,
    token: str = Depends(get_collection_token),
    store: InMemoryCollectionStore = Depends(get_collection_store),
) -> Response:
    store.delete_collection(collection_id, token)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/collections/{collection_id}/documents",
    response_model=IngestDocumentsResponse,
    tags=["documents"],
)
async def upload_documents(
    collection_id: str,
    files: list[UploadFile] = File(...),
    token: str = Depends(get_collection_token),
    settings: Settings = Depends(get_app_settings),
    store: InMemoryCollectionStore = Depends(get_collection_store),
    ingestion: IngestionService = Depends(get_ingestion_service),
) -> IngestDocumentsResponse:
    if not files:
        raise ValueError("Provide at least one PDF file to upload")
    if len(files) > settings.MAX_UPLOAD_FILES:
        for upload in files:
            await upload.close()
        raise ValueError(f"Upload batch exceeds the maximum of {settings.MAX_UPLOAD_FILES} files per request")

    # Verify collection ownership before reading upload payloads into memory.
    try:
        await run_in_threadpool(store.get_collection, collection_id, token)

        max_file_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
        remaining_request_bytes = max(settings.MAX_COLLECTION_BYTES + max_file_bytes, max_file_bytes * 5)

        uploaded_payloads: list[UploadedFileData] = []
        for upload in files:
            content = await _read_bounded_upload(
                upload,
                max_file_bytes=max_file_bytes,
                max_upload_mb=settings.MAX_UPLOAD_MB,
                remaining_request_bytes=remaining_request_bytes,
            )
            remaining_request_bytes -= len(content)
            uploaded_payloads.append(
                UploadedFileData(file_name=upload.filename or "document.pdf", content=content)
            )
    finally:
        for upload in files:
            await upload.close()

    outcome = await run_in_threadpool(ingestion.ingest, collection_id, token, uploaded_payloads)
    return IngestDocumentsResponse(
        collection_id=collection_id,
        added_documents=[_to_document_info(doc) for doc in outcome.added_documents],
        skipped_duplicates=outcome.skipped_duplicates,
        errors=[IngestErrorItem(file_name=err.file_name, detail=err.detail) for err in outcome.errors],
        total_documents=outcome.total_documents,
        total_passages=outcome.total_passages,
    )


@router.get(
    "/collections/{collection_id}/documents",
    response_model=DocumentListResponse,
    tags=["documents"],
)
def list_documents(
    collection_id: str,
    token: str = Depends(get_collection_token),
    store: InMemoryCollectionStore = Depends(get_collection_store),
) -> DocumentListResponse:
    state = store.get_collection(collection_id, token)
    with state.lock:
        docs = [_to_document_info(doc) for doc in state.documents.values()]
    return DocumentListResponse(collection_id=collection_id, documents=docs)


@router.delete(
    "/collections/{collection_id}/documents/{document_id}",
    response_model=DocumentDeleteResponse,
    tags=["documents"],
)
def delete_document(
    collection_id: str,
    document_id: str,
    token: str = Depends(get_collection_token),
    ingestion: IngestionService = Depends(get_ingestion_service),
) -> DocumentDeleteResponse:
    total_documents, total_passages = ingestion.delete_document(collection_id, token, document_id)
    return DocumentDeleteResponse(
        collection_id=collection_id,
        deleted_document_id=document_id,
        total_documents=total_documents,
        total_passages=total_passages,
    )


@router.get(
    "/collections/{collection_id}/documents/{document_id}/download",
    tags=["documents"],
)
def download_document(
    collection_id: str,
    document_id: str,
    token: str = Depends(get_collection_token),
    documents: IngestionService = Depends(get_document_service),
) -> Response:
    file_name, raw_bytes = documents.get_document_file(collection_id, token, document_id)
    ascii_name = re.sub(r'[^\x20-\x7e]|["\\;]', "_", file_name) or "document.pdf"
    disposition = f'attachment; filename="{ascii_name}"'
    if ascii_name != file_name:
        disposition = f"{disposition}; filename*=UTF-8''{quote(file_name, safe='')}"
    return Response(
        content=raw_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": disposition},
    )


@router.get(
    "/collections/{collection_id}/documents/{document_id}/preview/{page_number}",
    tags=["documents"],
)
def preview_document_page(
    collection_id: str,
    document_id: str,
    page_number: int,
    excerpt: str = Query(default="", max_length=2000),
    dark: bool = Query(default=False),
    token: str = Depends(get_collection_token),
    documents: IngestionService = Depends(get_document_service),
) -> Response:
    png_bytes, matched = documents.render_page_preview(
        collection_id,
        token,
        document_id,
        page_number,
        excerpt=excerpt,
        dark=dark,
    )
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"X-Excerpt-Matched": "true" if matched else "false"},
    )


@router.post(
    "/collections/{collection_id}/search",
    response_model=SearchResponse,
    tags=["retrieval"],
)
def search_collection(
    collection_id: str,
    payload: SearchRequest,
    token: str = Depends(get_collection_token),
    retrieval: RetrievalService = Depends(get_retrieval_service),
) -> SearchResponse:
    raw_hits = retrieval.search(
        collection_id,
        token,
        payload.query,
        k=payload.k,
        methods=payload.methods,
        include_fields=payload.include_fields,
    )
    results = {
        method: [
            SearchHitSchema(
                passage_id=hit.passage_id,
                document_id=hit.document_id,
                file_name=hit.file_name,
                page_number=hit.page_number,
                text=hit.text,
                score=hit.score,
                rank=hit.rank,
                method=hit.method,
                excerpt=hit.excerpt,
                fields=[RelevantFieldSchema(label=label, value=value) for label, value in hit.fields],
            )
            for hit in hits
        ]
        for method, hits in raw_hits.items()
    }
    return SearchResponse(
        collection_id=collection_id,
        query=payload.query,
        k=payload.k,
        results=results,
    )


@router.post(
    "/collections/{collection_id}/evaluate",
    response_model=EvaluateResponse,
    tags=["evaluation"],
)
def evaluate_collection(
    collection_id: str,
    payload: EvaluateRequest,
    token: str = Depends(get_collection_token),
    evaluation: EvaluationService = Depends(get_evaluation_service),
) -> EvaluateResponse:
    raw_examples = [
        {
            "query": example.query,
            "relevant": [
                {
                    "file": target.file,
                    **({"page": target.page} if target.page is not None else {}),
                    **({"passage_id": target.passage_id} if target.passage_id is not None else {}),
                    **({"relevance": target.relevance} if target.relevance is not None else {}),
                }
                for target in example.relevant
            ],
        }
        for example in payload.examples
    ]
    summaries = evaluation.evaluate(
        collection_id,
        token,
        raw_examples,
        k=payload.k,
        methods=payload.methods,
        include_extended=True,
    )
    return EvaluateResponse(
        collection_id=collection_id,
        k=payload.k,
        query_count=len(raw_examples),
        metrics={
            method: EvaluationSummarySchema(**metrics)
            for method, metrics in summaries.items()
        },
    )


@router.get(
    "/benchmarks/latest",
    tags=["evaluation"],
)
def get_latest_benchmark_results(
    settings: Settings = Depends(get_app_settings),
) -> JSONResponse:
    """Serve pre-generated Phase 6 benchmark artifact JSON without running heavy inference."""
    artifact_path = settings.BENCHMARK_RESULTS_PATH
    if not artifact_path.is_file():
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": "No pre-generated benchmark artifact is available yet.", "code": "BENCHMARK_NOT_FOUND"},
        )
    try:
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Failed to read benchmark results artifact.", "code": "BENCHMARK_READ_FAILED"},
        )
    return JSONResponse(status_code=status.HTTP_200_OK, content=payload)
