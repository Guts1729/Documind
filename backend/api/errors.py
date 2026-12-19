"""Centralized FastAPI exception handlers and HTTP-level domain errors."""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.api.schemas import ErrorResponse
from backend.observability import request_id_var
from backend.services.ingestion import IndexBuildError, PageNotFoundError
from backend.services.retrieval import EmptyCollectionError
from backend.store.memory import (
    CollectionLimitError,
    CollectionNotFoundError,
    CollectionRecoveryError,
    DocumentNotFoundError,
    InvalidCollectionTokenError,
    StoragePersistenceError,
)


logger = logging.getLogger("documind.api")


class PayloadTooLargeError(ValueError):
    """Raised when an uploaded payload exceeds configured size limits."""


class ModelNotReadyError(RuntimeError):
    """Raised when an endpoint requires the embedding model before it is ready."""


def _current_request_id(request: Request) -> str | None:
    req_id = getattr(request.state, "request_id", None)
    if req_id:
        return str(req_id)
    ctx_id = request_id_var.get()
    return None if ctx_id == "-" else ctx_id


def _error_response(request: Request, status_code: int, code: str, detail: str) -> JSONResponse:
    req_id = _current_request_id(request)
    body = ErrorResponse(detail=detail, code=code, request_id=req_id).model_dump()
    headers = {"X-Request-ID": req_id} if req_id else None
    return JSONResponse(status_code=status_code, content=body, headers=headers)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach consistent JSON exception handlers that never leak tokens or tracebacks."""

    @app.exception_handler(InvalidCollectionTokenError)
    async def _handle_invalid_token(request: Request, _exc: InvalidCollectionTokenError) -> JSONResponse:
        logger.warning("Unauthorized collection access on %s %s", request.method, request.url.path)
        return _error_response(
            request,
            status.HTTP_401_UNAUTHORIZED,
            "INVALID_COLLECTION_TOKEN",
            "Invalid or missing collection token",
        )

    @app.exception_handler(CollectionNotFoundError)
    async def _handle_collection_not_found(request: Request, _exc: CollectionNotFoundError) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_404_NOT_FOUND,
            "COLLECTION_NOT_FOUND",
            "Collection not found",
        )

    @app.exception_handler(DocumentNotFoundError)
    async def _handle_document_not_found(request: Request, _exc: DocumentNotFoundError) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_404_NOT_FOUND,
            "DOCUMENT_NOT_FOUND",
            "Document not found",
        )

    @app.exception_handler(PageNotFoundError)
    async def _handle_page_not_found(request: Request, exc: PageNotFoundError) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_404_NOT_FOUND,
            "PAGE_NOT_FOUND",
            str(exc),
        )

    @app.exception_handler(PayloadTooLargeError)
    async def _handle_payload_too_large(request: Request, exc: PayloadTooLargeError) -> JSONResponse:
        logger.warning("Payload rejected (%s) on %s %s", exc, request.method, request.url.path)
        return _error_response(
            request,
            status.HTTP_413_CONTENT_TOO_LARGE,
            "UPLOAD_TOO_LARGE",
            str(exc),
        )

    @app.exception_handler(CollectionLimitError)
    async def _handle_collection_limit(request: Request, exc: CollectionLimitError) -> JSONResponse:
        logger.warning("Collection limit reached on %s %s: %s", request.method, request.url.path, exc)
        return _error_response(
            request,
            status.HTTP_400_BAD_REQUEST,
            "COLLECTION_LIMIT_REACHED",
            str(exc),
        )

    @app.exception_handler(EmptyCollectionError)
    async def _handle_empty_collection(request: Request, exc: EmptyCollectionError) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_400_BAD_REQUEST,
            "EMPTY_COLLECTION",
            str(exc),
        )

    @app.exception_handler(ModelNotReadyError)
    async def _handle_model_not_ready(request: Request, exc: ModelNotReadyError) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "MODEL_NOT_READY",
            str(exc),
        )

    @app.exception_handler(CollectionRecoveryError)
    async def _handle_collection_recovery(request: Request, exc: CollectionRecoveryError) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            exc.code,
            str(exc),
        )

    @app.exception_handler(StoragePersistenceError)
    async def _handle_storage_persistence(request: Request, exc: StoragePersistenceError) -> JSONResponse:
        logger.error("Persistence failure on %s %s: %s", request.method, request.url.path, type(exc).__name__)
        return _error_response(
            request,
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "STORAGE_PERSISTENCE_FAILED",
            "Could not persist collection changes safely.",
        )

    @app.exception_handler(IndexBuildError)
    async def _handle_index_build_error(request: Request, exc: IndexBuildError) -> JSONResponse:
        logger.error("Index build failure on %s %s: %s", request.method, request.url.path, type(exc).__name__)
        return _error_response(
            request,
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INDEX_BUILD_FAILED",
            "Could not build search indexes for the collection.",
        )

    @app.exception_handler(ValueError)
    async def _handle_value_error(request: Request, exc: ValueError) -> JSONResponse:
        return _error_response(
            request,
            status.HTTP_400_BAD_REQUEST,
            "INVALID_REQUEST",
            str(exc),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        parts = []
        for err in exc.errors():
            loc = ".".join(str(item) for item in err.get("loc", ()) if item != "body")
            msg = err.get("msg", "Invalid input")
            parts.append(f"{loc}: {msg}" if loc else msg)
        detail = "; ".join(parts) or "Request validation failed"
        return _error_response(
            request,
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "VALIDATION_ERROR",
            detail,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = "An unexpected internal error occurred." if exc.status_code >= 500 else str(exc.detail)
        return _error_response(
            request,
            exc.status_code,
            "HTTP_ERROR",
            detail,
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, _exc: Exception) -> JSONResponse:
        logger.exception("Unhandled backend error on %s %s", request.method, request.url.path)
        return _error_response(
            request,
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INTERNAL_SERVER_ERROR",
            "An unexpected internal error occurred.",
        )
