"""Persistent collection store backed by SQLite metadata and atomic PDF storage."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import hmac
import logging
import secrets
import threading
import time
from typing import TYPE_CHECKING, Any
import uuid

from backend.config import Settings
from backend.store.files import DocumentFileStore, ReconciliationReport
from backend.store.memory import (
    CollectionLimitError,
    CollectionNotFoundError,
    CollectionRecoveryError,
    CollectionState,
    DocumentNotFoundError,
    DocumentRecord,
    InvalidCollectionTokenError,
    StoragePersistenceError,
)
from backend.store.sqlite import PersistedDocumentRow, SQLiteMetadataStore
from core.ingest import extract_passages
from core.types import Passage

if TYPE_CHECKING:
    from backend.services.retrieval import RetrievalService


logger = logging.getLogger("documind.store.persistent")


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RecoveryReport:
    """Summary of startup collection and retrieval index recovery."""

    recovered_collections: int = 0
    recovered_documents: int = 0
    quarantined_documents: int = 0
    failed_collections: int = 0
    duration_ms: float = 0.0
    error: str | None = None


class PersistentCollectionStore:
    """Thread-safe collection store persisting metadata to SQLite and PDFs to disk."""

    def __init__(
        self,
        settings: Settings,
        *,
        clock: Callable[[], float] | None = None,
        sqlite_store: SQLiteMetadataStore | None = None,
        file_store: DocumentFileStore | None = None,
        lazy_init: bool = False,
    ) -> None:
        self._settings = settings
        # Wall-clock default is required because collection TTL survives process restarts.
        self._clock = clock or time.time
        self._lock = threading.RLock()
        assert settings.DOCUMIND_DATABASE_PATH is not None
        assert settings.DOCUMIND_DOCUMENTS_DIR is not None
        self._sqlite = sqlite_store or SQLiteMetadataStore(settings.DOCUMIND_DATABASE_PATH)
        self._files = file_store or DocumentFileStore(settings.DOCUMIND_DOCUMENTS_DIR)
        self._collections: dict[str, CollectionState] = {}
        self._initialized = False
        self._last_reconciliation = ReconciliationReport()
        if not lazy_init:
            self.initialize()

    def initialize(self) -> None:
        """Initialize SQLite schema, reconcile orphan files, and load unexpired collections."""
        with self._lock:
            if self._initialized:
                return
            now = self._clock()
            self._sqlite.initialize()
            self._files.initialize()

            expired_ids = self._sqlite.purge_expired_collections(now)
            for cid in expired_ids:
                self._files.delete_collection_dir(cid)

            collections = self._sqlite.list_collections()
            valid_ids = {row.collection_id for row in collections}
            active_keys = self._sqlite.list_storage_keys(status="active")
            quarantine_keys = self._sqlite.list_storage_keys(status="quarantined")
            self._last_reconciliation = self._files.reconcile(
                valid_ids,
                active_keys,
                quarantine_keys,
            )

            all_active_docs = self._sqlite.list_documents(include_quarantined=False)
            docs_by_collection: dict[str, list[PersistedDocumentRow]] = {}
            for doc_row in all_active_docs:
                docs_by_collection.setdefault(doc_row.collection_id, []).append(doc_row)

            ttl = float(self._settings.COLLECTION_TTL_SECONDS)
            loaded: dict[str, CollectionState] = {}
            for row in collections:
                doc_rows = docs_by_collection.get(row.collection_id, [])
                documents: dict[str, DocumentRecord] = {}
                indexed_hashes: set[str] = set()
                total_bytes = 0
                for doc_row in doc_rows:
                    record = DocumentRecord(
                        document_id=doc_row.document_id,
                        file_name=doc_row.stored_filename,
                        original_name=doc_row.original_filename,
                        sha256=doc_row.content_hash,
                        page_count=doc_row.page_count,
                        size_bytes=doc_row.file_size,
                        raw_bytes=b"",
                        passages=(),
                        created_at=doc_row.created_at,
                        storage_key=doc_row.storage_key,
                        status="active",
                        persisted_passage_count=doc_row.passage_count,
                    )
                    documents[record.document_id] = record
                    indexed_hashes.add(record.sha256)
                    total_bytes += record.size_bytes

                state = CollectionState(
                    collection_id=row.collection_id,
                    token_hash=row.token_hash,
                    created_at=row.created_at,
                    last_accessed_at=max(row.created_at, row.expires_at - ttl),
                    documents=documents,
                    indexed_hashes=indexed_hashes,
                    total_bytes=total_bytes,
                    expires_at=row.expires_at,
                    ttl_persisted_at=row.updated_at,
                    recovery_state="ready" if not documents else "pending",
                )
                loaded[row.collection_id] = state

            self._collections = loaded
            self._initialized = True
            logger.info(
                "Initialized persistent store collections=%d expired_purged=%d reconciled_tmp=%d reconciled_files=%d reconciled_dirs=%d",
                len(loaded),
                len(expired_ids),
                self._last_reconciliation.tmp_removed,
                self._last_reconciliation.orphan_files_removed,
                self._last_reconciliation.orphan_dirs_removed,
            )

    def close(self) -> None:
        """Close underlying SQLite resources."""
        with self._lock:
            self._sqlite.close()

    @property
    def last_reconciliation(self) -> ReconciliationReport:
        return self._last_reconciliation

    def _is_expired(self, state: CollectionState, now: float) -> bool:
        if state.expires_at > 0.0:
            return now >= state.expires_at
        return (now - state.last_accessed_at) >= self._settings.COLLECTION_TTL_SECONDS

    def _remove_expired_collection(self, collection_id: str) -> None:
        state = self._collections.pop(collection_id, None)
        self._sqlite.delete_collection(collection_id)
        self._files.delete_collection_dir(collection_id)
        if state is not None:
            logger.info(
                "Expired collection=%s (active=%d)",
                collection_id,
                len(self._collections),
            )

    def _purge_expired_locked(self, now: float) -> int:
        expired_ids = [
            cid for cid, state in self._collections.items()
            if self._is_expired(state, now)
        ]
        for cid in expired_ids:
            self._remove_expired_collection(cid)

        db_expired = self._sqlite.purge_expired_collections(now)
        for cid in db_expired:
            if cid not in expired_ids:
                self._collections.pop(cid, None)
                self._files.delete_collection_dir(cid)

        total_removed = len(set(expired_ids) | set(db_expired))
        if total_removed:
            logger.info("Purged %d expired collection(s)", total_removed)
        return total_removed

    def cleanup_expired(self) -> int:
        """Idempotently remove all expired collections and orphaned storage files."""
        with self._lock:
            self.initialize()
            now = self._clock()
            removed = self._purge_expired_locked(now)
            valid_ids = set(self._collections.keys())
            active_keys = self._sqlite.list_storage_keys(status="active")
            quarantine_keys = self._sqlite.list_storage_keys(status="quarantined")
            self._files.reconcile(valid_ids, active_keys, quarantine_keys)
            return removed

    def create_collection(self) -> tuple[CollectionState, str]:
        """Create a new persistent collection and return (state, plaintext_token)."""
        now = self._clock()
        ttl = float(self._settings.COLLECTION_TTL_SECONDS)
        expires_at = now + ttl
        with self._lock:
            self.initialize()
            self._purge_expired_locked(now)
            if len(self._collections) >= self._settings.MAX_COLLECTIONS:
                raise CollectionLimitError(
                    f"Maximum active collection limit ({self._settings.MAX_COLLECTIONS}) reached"
                )
            collection_id = str(uuid.uuid4())
            token = secrets.token_urlsafe(32)
            token_hash = _hash_token(token)
            try:
                self._sqlite.insert_collection(collection_id, token_hash, now, now, expires_at)
            except Exception as exc:
                raise StoragePersistenceError("Failed to create persistent collection") from exc

            state = CollectionState(
                collection_id=collection_id,
                token_hash=token_hash,
                created_at=now,
                last_accessed_at=now,
                expires_at=expires_at,
                ttl_persisted_at=now,
                recovery_state="ready",
            )
            self._collections[collection_id] = state
            logger.info(
                "Created persistent collection=%s (active=%d)",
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
            self.initialize()
            state = self._collections.get(collection_id)
            if state is None:
                raise CollectionNotFoundError("Collection not found")
            if self._is_expired(state, now):
                self._remove_expired_collection(collection_id)
                raise CollectionNotFoundError("Collection not found")
            if not hmac.compare_digest(provided_hash, state.token_hash):
                raise InvalidCollectionTokenError("Invalid or missing collection token")

            ttl = float(self._settings.COLLECTION_TTL_SECONDS)
            new_expires_at = now + ttl
            state.last_accessed_at = now
            state.expires_at = new_expires_at

            interval = float(self._settings.TTL_PERSIST_INTERVAL_SECONDS)
            if interval == 0.0 or (now - state.ttl_persisted_at) >= interval:
                try:
                    self._sqlite.update_collection_ttl(collection_id, now, new_expires_at)
                    state.ttl_persisted_at = now
                except Exception:
                    logger.warning("Deferred TTL persistence update failed for collection=%s", collection_id)
            return state

    def delete_collection(self, collection_id: str, token: str) -> None:
        """Delete a collection and all associated metadata and PDF files."""
        if not token:
            raise InvalidCollectionTokenError("Invalid or missing collection token")
        if not collection_id:
            raise CollectionNotFoundError("Collection not found")
        now = self._clock()
        provided_hash = _hash_token(token)
        with self._lock:
            self.initialize()
            state = self._collections.get(collection_id)
            if state is None:
                raise CollectionNotFoundError("Collection not found")
            if self._is_expired(state, now):
                self._remove_expired_collection(collection_id)
                raise CollectionNotFoundError("Collection not found")
            if not hmac.compare_digest(provided_hash, state.token_hash):
                raise InvalidCollectionTokenError("Invalid or missing collection token")
            self._collections.pop(collection_id, None)

        # Acquire collection lock outside store lock to serialize with any active upload/search
        # without inverting lock acquisition order.
        with state.lock:
            try:
                self._sqlite.delete_collection(collection_id)
            except Exception as exc:
                raise StoragePersistenceError("Failed to delete persistent collection") from exc
            try:
                self._files.delete_collection_dir(collection_id)
            except Exception:
                logger.warning("Failed to delete files for collection=%s; startup cleanup will retry", collection_id)

        logger.info("Deleted persistent collection=%s", collection_id)

    def active_collection_count(self) -> int:
        """Return the number of non-expired active collections."""
        with self._lock:
            self.initialize()
            self._purge_expired_locked(self._clock())
            return len(self._collections)

    def persist_documents(
        self,
        state: CollectionState,
        records: list[DocumentRecord],
        raw_contents: dict[str, bytes],
    ) -> None:
        """Atomically write PDF files to disk and commit document metadata to SQLite.

        Must be called while holding ``state.lock``.
        """
        if not records:
            return
        now = self._clock()
        expires_at = now + float(self._settings.COLLECTION_TTL_SECONDS)
        written_keys: list[str] = []
        rows: list[PersistedDocumentRow] = []

        try:
            for rec in records:
                content = raw_contents[rec.document_id]
                storage_key = self._files.write_pdf_atomic(
                    state.collection_id,
                    rec.document_id,
                    content,
                )
                written_keys.append(storage_key)
                rec.storage_key = storage_key
                rec.raw_bytes = b""
                rows.append(
                    PersistedDocumentRow(
                        document_id=rec.document_id,
                        collection_id=state.collection_id,
                        original_filename=rec.original_name,
                        stored_filename=rec.file_name,
                        storage_key=storage_key,
                        file_size=rec.size_bytes,
                        page_count=rec.page_count,
                        passage_count=len(rec.passages),
                        created_at=rec.created_at,
                        content_hash=rec.sha256,
                        status="active",
                    )
                )

            self._sqlite.insert_documents_and_touch_collection(
                state.collection_id,
                rows,
                updated_at=now,
                expires_at=expires_at,
            )
            state.last_accessed_at = now
            state.expires_at = expires_at
            state.ttl_persisted_at = now
        except Exception as exc:
            for key in written_keys:
                try:
                    self._files.delete_file(key)
                except OSError:
                    pass
            for rec in records:
                rec.storage_key = None
            raise StoragePersistenceError("Could not persist uploaded document(s)") from exc

    def delete_document_record(self, state: CollectionState, document_id: str) -> str | None:
        """Delete a document row from SQLite inside a transaction and return its storage_key."""
        now = self._clock()
        expires_at = now + float(self._settings.COLLECTION_TTL_SECONDS)
        try:
            storage_key = self._sqlite.delete_document_and_touch_collection(
                state.collection_id,
                document_id,
                updated_at=now,
                expires_at=expires_at,
            )
        except Exception as exc:
            raise StoragePersistenceError("Could not delete persisted document metadata") from exc
        state.last_accessed_at = now
        state.expires_at = expires_at
        state.ttl_persisted_at = now
        return storage_key

    def delete_document_file(self, storage_key: str | None) -> None:
        """Remove a stored PDF file after metadata deletion has committed."""
        if not storage_key:
            return
        try:
            self._files.delete_file(storage_key)
        except OSError:
            logger.warning("Could not unlink deleted PDF file immediately; reconciliation will clean it up")

    def read_document_bytes(
        self,
        state: CollectionState,
        document_id: str,
        *,
        retrieval: RetrievalService | None = None,
    ) -> bytes:
        """Read PDF bytes for an active document, quarantining missing/unreadable backing files."""
        doc = state.documents.get(document_id)
        if doc is None:
            raise DocumentNotFoundError("Document not found")
        if doc.raw_bytes:
            return doc.raw_bytes
        if not doc.storage_key:
            self.quarantine_document(state, document_id, reason="missing_storage_key", retrieval=retrieval)
            raise DocumentNotFoundError("Document not found")
        try:
            return self._files.read_pdf(doc.storage_key)
        except FileNotFoundError as exc:
            self.quarantine_document(state, document_id, reason="missing_file", retrieval=retrieval)
            raise DocumentNotFoundError("Document not found") from exc
        except (OSError, ValueError) as exc:
            self.quarantine_document(state, document_id, reason="unreadable_file", retrieval=retrieval)
            raise DocumentNotFoundError("Document not found") from exc

    def quarantine_document(
        self,
        state: CollectionState,
        document_id: str,
        *,
        reason: str,
        retrieval: RetrievalService | None = None,
    ) -> None:
        """Mark an unusable document quarantined in SQLite, move file to _quarantine/, and update state."""
        with state.lock:
            doc = state.documents.pop(document_id, None)
            storage_key = doc.storage_key if doc is not None else None
            if storage_key:
                try:
                    self._files.quarantine_file(storage_key)
                except (OSError, ValueError):
                    logger.warning("Failed moving file into quarantine for collection=%s document=%s", state.collection_id, document_id)

            try:
                self._sqlite.mark_document_quarantined(
                    state.collection_id,
                    document_id,
                    reason,
                    self._clock(),
                )
            except Exception:
                logger.exception("Failed updating quarantine metadata for collection=%s document=%s", state.collection_id, document_id)

            remaining_passages: list[Passage] = []
            remaining_passage_doc_ids: dict[str, str] = {}
            remaining_hashes: set[str] = set()
            remaining_bytes = 0
            for did, remaining_doc in state.documents.items():
                remaining_hashes.add(remaining_doc.sha256)
                remaining_bytes += remaining_doc.size_bytes
                remaining_passages.extend(remaining_doc.passages)
                for passage in remaining_doc.passages:
                    remaining_passage_doc_ids[passage.passage_id] = did

            state.indexed_hashes = remaining_hashes
            state.total_bytes = remaining_bytes
            state.passages = remaining_passages
            state.passage_document_ids = remaining_passage_doc_ids

            if not remaining_passages:
                state.semantic_index = None
                state.lexical_index = None
                state.bm25_index = None
            elif retrieval is not None and state.recovery_state == "ready":
                try:
                    indexes = retrieval.build_indexes(remaining_passages)
                    state.semantic_index = indexes.semantic_index
                    state.lexical_index = indexes.lexical_index
                    state.bm25_index = indexes.bm25_index
                except Exception as exc:
                    state.recovery_state = "failed"
                    state.recovery_error = f"{type(exc).__name__}"
                    state.semantic_index = None
                    state.lexical_index = None
                    state.bm25_index = None

            logger.warning(
                "Quarantined document=%s collection=%s reason=%s remaining_docs=%d",
                document_id,
                state.collection_id,
                reason,
                len(state.documents),
            )

    def recover_collections(self, retrieval: RetrievalService) -> RecoveryReport:
        """Reconstruct passages and rebuild retrieval indexes for all pending collections."""
        started_at = time.monotonic()
        with self._lock:
            candidate_ids = [
                cid
                for cid, state in self._collections.items()
                if state.recovery_state in ("pending", "failed")
            ]

        recovered_collections = 0
        recovered_documents = 0
        quarantined_documents = 0
        failed_collections = 0

        for cid in candidate_ids:
            with self._lock:
                state = self._collections.get(cid)
                if state is None:
                    continue
                if self._is_expired(state, self._clock()):
                    self._remove_expired_collection(cid)
                    continue

            with state.lock:
                with self._lock:
                    if cid not in self._collections:
                        continue
                if state.recovery_state == "ready":
                    continue
                state.recovery_state = "recovering"
                state.recovery_error = None

                doc_list = list(state.documents.values())
                surviving_docs: list[DocumentRecord] = []
                all_passages: list[Passage] = []
                passage_doc_ids: dict[str, str] = {}
                surviving_hashes: set[str] = set()
                total_bytes = 0

                for doc in doc_list:
                    if not doc.storage_key:
                        self.quarantine_document(state, doc.document_id, reason="missing_storage_key")
                        quarantined_documents += 1
                        continue
                    try:
                        raw_bytes = self._files.read_pdf(doc.storage_key)
                    except FileNotFoundError:
                        self.quarantine_document(state, doc.document_id, reason="missing_file")
                        quarantined_documents += 1
                        continue
                    except (OSError, ValueError):
                        self.quarantine_document(state, doc.document_id, reason="unreadable_file")
                        quarantined_documents += 1
                        continue

                    try:
                        extracted = tuple(
                            extract_passages(
                                raw_bytes,
                                doc.file_name,
                                max_pages=self._settings.MAX_PDF_PAGES,
                                chunk_words=self._settings.CHUNK_WORDS,
                                overlap_words=self._settings.CHUNK_OVERLAP_WORDS,
                            )
                        )
                    except ValueError:
                        self.quarantine_document(state, doc.document_id, reason="corrupt_pdf")
                        quarantined_documents += 1
                        continue

                    updated_doc = DocumentRecord(
                        document_id=doc.document_id,
                        file_name=doc.file_name,
                        original_name=doc.original_name,
                        sha256=doc.sha256,
                        page_count=doc.page_count,
                        size_bytes=doc.size_bytes,
                        raw_bytes=b"",
                        passages=extracted,
                        created_at=doc.created_at,
                        storage_key=doc.storage_key,
                        status="active",
                    )
                    surviving_docs.append(updated_doc)
                    all_passages.extend(extracted)
                    for passage in extracted:
                        passage_doc_ids[passage.passage_id] = updated_doc.document_id
                    surviving_hashes.add(updated_doc.sha256)
                    total_bytes += updated_doc.size_bytes

                try:
                    indexes = retrieval.build_indexes(all_passages)
                except Exception as exc:
                    state.recovery_state = "failed"
                    state.recovery_error = f"{type(exc).__name__}"
                    failed_collections += 1
                    logger.error(
                        "Failed recovering indexes collection=%s docs=%d error_type=%s",
                        cid,
                        len(surviving_docs),
                        type(exc).__name__,
                    )
                    continue

                state.documents = {d.document_id: d for d in surviving_docs}
                state.indexed_hashes = surviving_hashes
                state.passages = all_passages
                state.passage_document_ids = passage_doc_ids
                state.total_bytes = total_bytes
                state.semantic_index = indexes.semantic_index
                state.lexical_index = indexes.lexical_index
                state.bm25_index = indexes.bm25_index
                state.recovery_state = "ready"
                state.recovery_error = None
                recovered_collections += 1
                recovered_documents += len(surviving_docs)

        duration_ms = round((time.monotonic() - started_at) * 1000, 1)
        logger.info(
            "Collection recovery completed collections=%d docs=%d quarantined=%d failed=%d duration_ms=%.1f",
            recovered_collections,
            recovered_documents,
            quarantined_documents,
            failed_collections,
            duration_ms,
        )
        return RecoveryReport(
            recovered_collections=recovered_collections,
            recovered_documents=recovered_documents,
            quarantined_documents=quarantined_documents,
            failed_collections=failed_collections,
            duration_ms=duration_ms,
            error=(
                f"{failed_collections} collection(s) failed index recovery"
                if failed_collections
                else None
            ),
        )

    def has_pending_recovery(self) -> bool:
        """Return True when any unexpired collection still requires startup index recovery."""
        with self._lock:
            return any(
                state.recovery_state in ("pending", "recovering", "failed")
                for state in self._collections.values()
            )

    def ensure_collection_ready(self, state: CollectionState) -> None:
        """Raise CollectionRecoveryError if the collection is still recovering or failed."""
        if state.recovery_state == "ready":
            return
        if state.recovery_state == "failed":
            raise CollectionRecoveryError(
                "Collection index recovery failed; operator recovery retry is required",
                code="COLLECTION_RECOVERY_FAILED",
            )
        raise CollectionRecoveryError(
            "Collection indexes are still recovering; retry shortly",
            code="COLLECTION_RECOVERING",
        )

    def list_quarantined_documents(self, collection_id: str) -> list[PersistedDocumentRow]:
        """Return quarantined document metadata rows for a collection (diagnostics/tests)."""
        rows = self._sqlite.list_documents(collection_id, include_quarantined=True)
        return [row for row in rows if row.status != "active"]
