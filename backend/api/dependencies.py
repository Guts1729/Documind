"""FastAPI dependency providers and shared model lifecycle manager."""
from __future__ import annotations

from collections.abc import Callable
import logging
import threading
import time
from typing import Any

from fastapi import Depends, Header, Request

from backend.api.errors import ModelNotReadyError
from backend.config import Settings
from backend.services.evaluation import EvaluationService
from backend.services.ingestion import IngestionService
from backend.services.retrieval import RetrievalService
from backend.store.memory import InMemoryCollectionStore, InvalidCollectionTokenError
from backend.store.persistent import PersistentCollectionStore, RecoveryReport


logger = logging.getLogger("documind.model")


def _default_model_loader(settings: Settings) -> Any:
    from sentence_transformers import SentenceTransformer

    cache_folder = str(settings.MODEL_CACHE_DIR) if settings.MODEL_CACHE_DIR else None
    return SentenceTransformer(settings.MODEL_NAME, cache_folder=cache_folder)


class ModelManager:
    """Manages shared embedding model initialization without blocking liveness probes."""

    def __init__(
        self,
        settings: Settings,
        *,
        model: Any | None = None,
        loader: Callable[[Settings], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._loader = loader or _default_model_loader
        self._lock = threading.Lock()
        self._model = model
        self._loading = False
        self._started = model is not None
        self._error: str | None = None
        self._settled_event = threading.Event()
        if model is not None:
            self._settled_event.set()

    @property
    def model_name(self) -> str:
        return self._settings.MODEL_NAME

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._model is not None

    @property
    def status_detail(self) -> str | None:
        with self._lock:
            if self._model is not None:
                return None
            if self._error is not None:
                return self._error
            if self._loading:
                return "Embedding model is loading"
            return "Embedding model has not been initialized"

    def start_loading(self) -> None:
        """Start loading the configured model in a background daemon thread."""
        with self._lock:
            if self._model is not None or self._loading or self._started:
                return
            self._loading = True
            self._started = True
            self._settled_event.clear()
        logger.info("Starting background initialization for model '%s'", self._settings.MODEL_NAME)
        thread = threading.Thread(
            target=self._load_worker,
            name="documind-model-loader",
            daemon=True,
        )
        thread.start()

    def retry_loading(self) -> bool:
        """Retry background model initialization if a previous attempt failed.

        Returns True if a new loading attempt was started, False otherwise.
        """
        with self._lock:
            if self._model is not None or self._loading or self._error is None:
                return False
            self._error = None
            self._loading = True
            self._started = True
            self._settled_event.clear()
        logger.info("Retrying initialization for model '%s'", self._settings.MODEL_NAME)
        thread = threading.Thread(
            target=self._load_worker,
            name="documind-model-loader",
            daemon=True,
        )
        thread.start()
        return True

    def wait_until_settled(self, timeout: float | None = None) -> bool:
        """Block until the current model loading attempt succeeds or fails."""
        return self._settled_event.wait(timeout=timeout)

    def _load_worker(self) -> None:
        started_at = time.monotonic()
        try:
            loaded = self._loader(self._settings)
        except Exception as exc:
            duration_ms = round((time.monotonic() - started_at) * 1000, 1)
            logger.exception(
                "Failed to load embedding model '%s' after %.1f ms",
                self._settings.MODEL_NAME,
                duration_ms,
            )
            with self._lock:
                self._error = f"Embedding model failed to load ({type(exc).__name__})"
                self._loading = False
                self._started = False
                self._settled_event.set()
            return
        duration_ms = round((time.monotonic() - started_at) * 1000, 1)
        with self._lock:
            self._model = loaded
            self._error = None
            self._loading = False
            self._settled_event.set()
        logger.info(
            "Loaded embedding model '%s' in %.1f ms",
            self._settings.MODEL_NAME,
            duration_ms,
        )

    def get_model(self) -> Any:
        with self._lock:
            if self._model is None:
                detail = self._error or "Embedding model is still loading; try again shortly."
                raise ModelNotReadyError(detail)
            return self._model


class RecoveryManager:
    """Coordinates non-blocking startup collection recovery and index reconstruction."""

    def __init__(
        self,
        settings: Settings,
        store: PersistentCollectionStore | InMemoryCollectionStore,
        model_manager: ModelManager,
    ) -> None:
        self._settings = settings
        self._store = store
        self._model_manager = model_manager
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._running = False
        has_pending = (
            store.has_pending_recovery()
            if isinstance(store, PersistentCollectionStore)
            else False
        )
        self._status = "pending" if has_pending else "ready"
        self._report = RecoveryReport()
        self._error: str | None = None

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._status == "ready" and self._error is None and self._report.failed_collections == 0

    @property
    def report(self) -> RecoveryReport:
        with self._lock:
            return self._report

    @property
    def status_detail(self) -> str | None:
        with self._lock:
            if self._status == "ready":
                return None
            if self._error is not None:
                return self._error
            if self._status == "recovering":
                return "Persisted collections are recovering search indexes"
            return "Persisted collections are waiting for recovery"

    def start(self) -> None:
        """Start background recovery once without blocking liveness probes."""
        with self._lock:
            if self._running:
                return
            has_pending = (
                self._store.has_pending_recovery()
                if isinstance(self._store, PersistentCollectionStore)
                else False
            )
            if not has_pending and self._status != "failed":
                self._status = "ready"
                return
            if has_pending and self._status == "ready":
                self._status = "pending"
            if self._status == "ready":
                return
            self._running = True
        thread = threading.Thread(
            target=self._recover_worker,
            name="documind-collection-recovery",
            daemon=True,
        )
        thread.start()

    def retry(self) -> bool:
        """Retry collection recovery if model loading or recovery previously failed."""
        started = False
        with self._lock:
            if self._running:
                return False
            has_pending = (
                self._store.has_pending_recovery()
                if isinstance(self._store, PersistentCollectionStore)
                else False
            )
            if self._model_manager.is_ready and (self._status == "failed" or has_pending):
                self._status = "pending"
                self._error = None
                self._running = True
                started = True
        if started:
            thread = threading.Thread(
                target=self._recover_worker,
                name="documind-collection-recovery",
                daemon=True,
            )
            thread.start()
            return True

        # If model wasn't ready because it failed, caller may retry model first and we wait for it.
        if not self._model_manager.is_ready and self._status == "failed":
            with self._lock:
                if not self._running:
                    self._status = "pending"
                    self._error = None
                    self._running = True
                    started = True
            if started:
                thread = threading.Thread(
                    target=self._recover_worker,
                    name="documind-collection-recovery",
                    daemon=True,
                )
                thread.start()
        return started

    def stop(self) -> None:
        self._stop_event.set()

    def _recover_worker(self) -> None:
        try:
            while not self._stop_event.is_set():
                if self._model_manager.wait_until_settled(timeout=0.25):
                    break
            if self._stop_event.is_set():
                return

            if not self._model_manager.is_ready:
                with self._lock:
                    self._status = "failed"
                    self._error = (
                        self._model_manager.status_detail
                        or "Cannot recover collections while embedding model is unavailable"
                    )
                return

            if not isinstance(self._store, PersistentCollectionStore):
                with self._lock:
                    self._status = "ready"
                    self._error = None
                return

            self._store.initialize()
            with self._lock:
                self._status = "recovering"
                self._error = None

            model = self._model_manager.get_model()
            retrieval = RetrievalService(self._store, model, settings=self._settings)
            report = self._store.recover_collections(retrieval)

            with self._lock:
                self._report = report
                if report.failed_collections > 0 or report.error is not None:
                    self._status = "failed"
                    self._error = report.error or "Collection recovery failed"
                else:
                    self._status = "ready"
                    self._error = None
        except Exception as exc:
            logger.exception("Collection recovery failed unexpectedly")
            with self._lock:
                self._status = "failed"
                self._error = f"Collection recovery failed ({type(exc).__name__})"
        finally:
            with self._lock:
                self._running = False


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_collection_store(request: Request) -> InMemoryCollectionStore | PersistentCollectionStore:
    return request.app.state.store


def get_model_manager(request: Request) -> ModelManager:
    return request.app.state.model_manager


def get_recovery_manager(request: Request) -> RecoveryManager:
    return request.app.state.recovery_manager


def get_collection_token(
    x_collection_token: str | None = Header(default=None, alias="X-Collection-Token"),
) -> str:
    if not x_collection_token or not x_collection_token.strip():
        raise InvalidCollectionTokenError("Invalid or missing collection token")
    return x_collection_token.strip()


def get_retrieval_service(
    settings: Settings = Depends(get_app_settings),
    store: InMemoryCollectionStore = Depends(get_collection_store),
    model_manager: ModelManager = Depends(get_model_manager),
) -> RetrievalService:
    return RetrievalService(store, model_manager.get_model(), settings=settings)


def get_document_service(
    settings: Settings = Depends(get_app_settings),
    store: InMemoryCollectionStore = Depends(get_collection_store),
) -> IngestionService:
    """Provide document access operations (download, preview) without requiring the model."""
    return IngestionService(settings, store)


def get_ingestion_service(
    settings: Settings = Depends(get_app_settings),
    store: InMemoryCollectionStore = Depends(get_collection_store),
    retrieval_service: RetrievalService = Depends(get_retrieval_service),
) -> IngestionService:
    return IngestionService(settings, store, retrieval_service)


def get_evaluation_service(
    settings: Settings = Depends(get_app_settings),
    store: InMemoryCollectionStore = Depends(get_collection_store),
) -> EvaluationService:
    return EvaluationService(store, settings=settings)
