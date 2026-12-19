"""FastAPI application factory, ASGI middleware, and shared lifespan setup for DocuMind."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import asynccontextmanager
import logging
import time
from typing import Any

from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.api.dependencies import ModelManager, RecoveryManager
from backend.api.errors import PayloadTooLargeError, register_exception_handlers
from backend.api.routes import router as api_router
from backend.api.schemas import ErrorResponse
from backend.config import Settings, get_settings
from backend.observability import configure_logging, request_id_var, sanitize_request_id
from backend.store.persistent import PersistentCollectionStore


logger = logging.getLogger("documind.http")


def _extract_header(headers: list[tuple[bytes, bytes]], name: bytes) -> str | None:
    target = name.lower()
    for key, value in headers:
        if key.lower() == target:
            return value.decode("latin-1")
    return None


class RequestContextAndLimitMiddleware:
    """Pure ASGI middleware for X-Request-ID, bounded non-multipart body reads, and access logs."""

    def __init__(self, app: ASGIApp, *, max_json_body_bytes: int) -> None:
        self.app = app
        self.max_json_body_bytes = max_json_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers: list[tuple[bytes, bytes]] = scope.get("headers") or []
        req_id = sanitize_request_id(_extract_header(headers, b"x-request-id"))
        scope.setdefault("state", {})["request_id"] = req_id
        token = request_id_var.set(req_id)
        started_at = time.monotonic()

        method = scope.get("method", "GET")
        path = scope.get("path", "")
        content_type = (_extract_header(headers, b"content-type") or "").lower()
        enforce_body_limit = "multipart/form-data" not in content_type

        if enforce_body_limit:
            raw_len = _extract_header(headers, b"content-length")
            if raw_len is not None:
                try:
                    content_length = int(raw_len)
                except ValueError:
                    content_length = -1
                if content_length < 0:
                    await self._send_early_error(
                        scope,
                        receive,
                        send,
                        status_code=status.HTTP_400_BAD_REQUEST,
                        code="INVALID_REQUEST",
                        detail="Invalid Content-Length header",
                        req_id=req_id,
                    )
                    request_id_var.reset(token)
                    return
                if content_length > self.max_json_body_bytes:
                    await self._send_early_error(
                        scope,
                        receive,
                        send,
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        code="UPLOAD_TOO_LARGE",
                        detail=f"Request body exceeds the {self.max_json_body_bytes} byte limit.",
                        req_id=req_id,
                    )
                    request_id_var.reset(token)
                    return

        bytes_received = 0
        body_limit_exceeded = False

        async def bounded_receive() -> Message:
            nonlocal bytes_received, body_limit_exceeded
            message = await receive()
            if enforce_body_limit and message.get("type") == "http.request":
                chunk = message.get("body", b"")
                bytes_received += len(chunk)
                if bytes_received > self.max_json_body_bytes:
                    body_limit_exceeded = True
                    raise PayloadTooLargeError(
                        f"Request body exceeds the {self.max_json_body_bytes} byte limit."
                    )
            return message

        status_code = 500
        response_started = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, response_started
            # FastAPI converts errors raised inside request.body() into HTTP 400;
            # suppress that fallback response so we return 413 UPLOAD_TOO_LARGE cleanly.
            if body_limit_exceeded and not response_started:
                return
            if message["type"] == "http.response.start":
                response_started = True
                status_code = int(message["status"])
                resp_headers = list(message.get("headers") or [])
                if not any(k.lower() == b"x-request-id" for k, _ in resp_headers):
                    resp_headers.append((b"x-request-id", req_id.encode("ascii")))
                    message = {**message, "headers": resp_headers}
            await send(message)

        try:
            await self.app(scope, bounded_receive, send_with_request_id)
            if body_limit_exceeded and not response_started:
                status_code = status.HTTP_413_CONTENT_TOO_LARGE
                await self._send_early_error(
                    scope,
                    receive,
                    send,
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    code="UPLOAD_TOO_LARGE",
                    detail=f"Request body exceeds the {self.max_json_body_bytes} byte limit.",
                    req_id=req_id,
                )
            duration_ms = round((time.monotonic() - started_at) * 1000, 1)
            if not path.endswith("/health/live"):
                logger.info("%s %s -> %d (%.1f ms)", method, path, status_code, duration_ms)
        finally:
            request_id_var.reset(token)

    async def _send_early_error(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        *,
        status_code: int,
        code: str,
        detail: str,
        req_id: str,
    ) -> None:
        body = ErrorResponse(detail=detail, code=code, request_id=req_id).model_dump()
        response = JSONResponse(
            status_code=status_code,
            content=body,
            headers={"X-Request-ID": req_id},
        )
        await response(scope, receive, send)


def create_app(
    *,
    settings: Settings | None = None,
    model: Any | None = None,
    model_loader: Callable[[Settings], Any] | None = None,
) -> FastAPI:
    """Build and configure the DocuMind FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.LOG_LEVEL)

    store = PersistentCollectionStore(resolved_settings, lazy_init=True)
    model_manager = ModelManager(
        resolved_settings,
        model=model,
        loader=model_loader,
    )
    recovery_manager = RecoveryManager(resolved_settings, store, model_manager)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info(
            "DocuMind backend starting (prefix=%s, model=%s, max_collections=%d)",
            resolved_settings.API_PREFIX,
            resolved_settings.MODEL_NAME,
            resolved_settings.MAX_COLLECTIONS,
        )
        try:
            store.initialize()
        except Exception as exc:
            logger.exception("Failed to initialize persistent storage on startup")
            with recovery_manager._lock:
                recovery_manager._status = "failed"
                recovery_manager._error = f"Persistent storage initialization failed ({type(exc).__name__})"
        if not model_manager.is_ready:
            model_manager.start_loading()
        recovery_manager.start()
        yield
        logger.info("DocuMind backend shutting down")
        recovery_manager.stop()
        store.close()

    app = FastAPI(
        title="DocuMind API",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.store = store
    app.state.model_manager = model_manager
    app.state.recovery_manager = recovery_manager

    if resolved_settings.CORS_ORIGINS:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_settings.CORS_ORIGINS,
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type", "X-Collection-Token", "X-Request-ID"],
        )

    app.add_middleware(
        RequestContextAndLimitMiddleware,
        max_json_body_bytes=resolved_settings.MAX_JSON_BODY_BYTES,
    )

    register_exception_handlers(app)
    app.include_router(api_router, prefix=resolved_settings.API_PREFIX)
    return app


app = create_app()
