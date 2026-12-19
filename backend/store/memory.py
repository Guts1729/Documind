"""Thread-safe in-memory collection store with TTL expiry and resource limits."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import hmac
import logging
import secrets
import threading
import time
from typing import Any
import uuid

from backend.config import Settings
from core.retrieval import BM25Index, SemanticIndex
from core.types import Passage


logger = logging.getLogger("documind.store")


class CollectionNotFoundError(LookupError):
    """Raised when a collection does not exist or has expired."""


class InvalidCollectionTokenError(CollectionNotFoundError):
    """Raised when a collection token is missing or fails verification."""


class DocumentNotFoundError(LookupError):
    """Raised when a document does not exist inside a collection."""


class CollectionLimitError(ValueError):
    """Raised when collection count or collection memory limits are exceeded."""


class CollectionRecoveryError(RuntimeError):
    """Raised when a collection is still recovering or failed startup recovery."""

    def __init__(self, message: str, *, code: str = "COLLECTION_RECOVERING") -> None:
        super().__init__(message)
        self.code = code


class StoragePersistenceError(RuntimeError):
    """Raised when metadata or document persistence fails unexpectedly."""


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass
class DocumentRecord:
    """Stored PDF document metadata, source bytes, and extracted passages."""

    document_id: str
    file_name: str
    original_name: str
    sha256: str
    page_count: int
    size_bytes: int
    raw_bytes: bytes
    passages: tuple[Passage, ...]
    created_at: float
    storage_key: str | None = None
    status: str = "active"
    persisted_passage_count: int | None = None


@dataclass
class CollectionState:
    """Isolated per-session document collection and search indexes."""

    collection_id: str
    token_hash: str
    created_at: float
    last_accessed_at: float
    lock: threading.RLock = field(default_factory=threading.RLock)
    documents: dict[str, DocumentRecord] = field(default_factory=dict)
    indexed_hashes: set[str] = field(default_factory=set)
    passages: list[Passage] = field(default_factory=list)
    passage_document_ids: dict[str, str] = field(default_factory=dict)
    semantic_index: SemanticIndex | None = None
    lexical_index: Any = None
    bm25_index: BM25Index | None = None
    total_bytes: int = 0
    expires_at: float = 0.0
    ttl_persisted_at: float = 0.0
    recovery_state: str = "ready"
    recovery_error: str | None = None

    @property
    def used_names(self) -> set[str]:
        return {doc.file_name for doc in self.documents.values()}

    @property
    def document_count(self) -> int:
        return len(self.documents)

    @property
    def passage_count(self) -> int:
        return len(self.passages)


class InMemoryCollectionStore:
    """Process-local, thread-safe collection store with TTL and size limits."""

    def __init__(self, settings: Settings, clock: Callable[[], float] | None = None) -> None:
        self._settings = settings
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._collections: dict[str, CollectionState] = {}

    def _is_expired(self, state: CollectionState, now: float) -> bool:
        return (now - state.last_accessed_at) >= self._settings.COLLECTION_TTL_SECONDS

    def _purge_expired_locked(self, now: float) -> int:
        expired_ids = [
            cid for cid, state in self._collections.items()
            if self._is_expired(state, now)
        ]
        for cid in expired_ids:
            self._collections.pop(cid, None)
        if expired_ids:
            logger.info("Purged %d expired collection(s)", len(expired_ids))
        return len(expired_ids)

    def cleanup_expired(self) -> int:
        """Remove all expired collections and return the number removed."""
        with self._lock:
            return self._purge_expired_locked(self._clock())

    def create_collection(self) -> tuple[CollectionState, str]:
        """Create a new isolated collection and return (state, plaintext_token)."""
        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            if len(self._collections) >= self._settings.MAX_COLLECTIONS:
                raise CollectionLimitError(
                    f"Maximum active collection limit ({self._settings.MAX_COLLECTIONS}) reached"
                )
            collection_id = str(uuid.uuid4())
            token = secrets.token_urlsafe(32)
            state = CollectionState(
                collection_id=collection_id,
                token_hash=_hash_token(token),
                created_at=time.time(),
                last_accessed_at=now,
            )
            self._collections[collection_id] = state
            logger.info(
                "Created collection=%s (active=%d)",
                collection_id,
                len(self._collections),
            )
            return state, token

    def get_collection(self, collection_id: str, token: str) -> CollectionState:
        """Return an active collection after constant-time token verification."""
        if not token:
            raise InvalidCollectionTokenError("Invalid or missing collection token")
        if not collection_id:
            raise CollectionNotFoundError("Collection not found")
        now = self._clock()
        provided_hash = _hash_token(token)
        with self._lock:
            state = self._collections.get(collection_id)
            if state is None:
                raise CollectionNotFoundError("Collection not found")
            if self._is_expired(state, now):
                self._collections.pop(collection_id, None)
                logger.info(
                    "Expired collection=%s (active=%d)",
                    collection_id,
                    len(self._collections),
                )
                raise CollectionNotFoundError("Collection not found")
            if not hmac.compare_digest(provided_hash, state.token_hash):
                raise InvalidCollectionTokenError("Invalid or missing collection token")
            state.last_accessed_at = now
            return state

    def delete_collection(self, collection_id: str, token: str) -> None:
        """Delete a collection after verifying its token."""
        if not token:
            raise InvalidCollectionTokenError("Invalid or missing collection token")
        if not collection_id:
            raise CollectionNotFoundError("Collection not found")
        now = self._clock()
        provided_hash = _hash_token(token)
        with self._lock:
            state = self._collections.get(collection_id)
            if state is None:
                raise CollectionNotFoundError("Collection not found")
            if self._is_expired(state, now):
                self._collections.pop(collection_id, None)
                logger.info(
                    "Expired collection=%s (active=%d)",
                    collection_id,
                    len(self._collections),
                )
                raise CollectionNotFoundError("Collection not found")
            if not hmac.compare_digest(provided_hash, state.token_hash):
                raise InvalidCollectionTokenError("Invalid or missing collection token")
            self._collections.pop(collection_id, None)
            logger.info(
                "Deleted collection=%s (active=%d)",
                collection_id,
                len(self._collections),
            )

    def active_collection_count(self) -> int:
        """Return the number of non-expired active collections."""
        with self._lock:
            self._purge_expired_locked(self._clock())
            return len(self._collections)
