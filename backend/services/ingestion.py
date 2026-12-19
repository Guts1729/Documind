"""Document ingestion, deduplication, deletion, and PDF preview service."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import hashlib
import logging
import os
from pathlib import PurePath
import re
import time
import uuid

from backend.config import Settings
from backend.services.retrieval import RetrievalService
from backend.store.memory import (
    CollectionRecoveryError,
    DocumentNotFoundError,
    DocumentRecord,
    InMemoryCollectionStore,
)
from core.ingest import extract_passages, source_preview
from core.types import Passage


logger = logging.getLogger("documind.ingestion")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]+")
_MAX_FILENAME_CHARS = 180


class IndexBuildError(RuntimeError):
    """Raised when building or rebuilding search indexes fails."""


class PageNotFoundError(LookupError):
    """Raised when a requested PDF page number is outside the document bounds."""


@dataclass(frozen=True)
class UploadedFileData:
    """Transport-agnostic representation of an uploaded PDF payload."""

    file_name: str
    content: bytes


@dataclass(frozen=True)
class IngestItemError:
    """Per-file error produced during batch ingestion."""

    file_name: str
    detail: str


@dataclass(frozen=True)
class IngestionOutcome:
    """Result summary returned after ingesting a batch of uploaded PDFs."""

    added_documents: list[DocumentRecord]
    skipped_duplicates: list[str]
    errors: list[IngestItemError]
    total_documents: int
    total_passages: int


def _sanitize_filename(raw_name: str) -> str:
    cleaned = _CONTROL_CHARS.sub("", raw_name or "")
    normalized = cleaned.replace("\\", "/")
    base = PurePath(normalized).name.strip()
    if not base or base in {".", ".."}:
        return "document.pdf"
    if len(base) > _MAX_FILENAME_CHARS:
        stem, ext = os.path.splitext(base)
        ext = ext[:20]
        keep = max(1, _MAX_FILENAME_CHARS - len(ext))
        base = f"{stem[:keep]}{ext}"
    return base


def _disambiguate_filename(base_name: str, used_names: set[str]) -> str:
    stem, extension = os.path.splitext(base_name)
    display_name = base_name
    suffix = 2
    while display_name in used_names:
        display_name = f"{stem} ({suffix}){extension}"
        suffix += 1
    return display_name


def _retag_passages(passages: Sequence[Passage], file_name: str) -> tuple[Passage, ...]:
    per_page_counts: dict[int, int] = {}
    updated: list[Passage] = []
    for passage in passages:
        chunk_index = per_page_counts.get(passage.page_number, 0) + 1
        per_page_counts[passage.page_number] = chunk_index
        updated.append(
            replace(
                passage,
                passage_id=f"{file_name}:{passage.page_number}:{chunk_index}",
                file_name=file_name,
            )
        )
    return tuple(updated)


class IngestionService:
    """Owns PDF validation, deduplication, passage extraction, and index updates."""

    def __init__(
        self,
        settings: Settings,
        store: InMemoryCollectionStore,
        retrieval_service: RetrievalService | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._retrieval = retrieval_service

    def _require_retrieval(self) -> RetrievalService:
        if self._retrieval is None:
            raise RuntimeError("RetrievalService is required for index mutations")
        return self._retrieval

    def ingest(
        self,
        collection_id: str,
        token: str,
        files: Sequence[UploadedFileData],
    ) -> IngestionOutcome:
        """Validate, deduplicate, extract passages, and atomically update collection indexes."""
        retrieval = self._require_retrieval()
        started_at = time.monotonic()
        state = self._store.get_collection(collection_id, token)
        max_upload_bytes = self._settings.MAX_UPLOAD_MB * 1024 * 1024

        with state.lock:
            if hasattr(self._store, "ensure_collection_ready"):
                self._store.ensure_collection_ready(state)
            known_hashes = set(state.indexed_hashes)
            used_names = state.used_names
            projected_bytes = state.total_bytes
            projected_docs = state.document_count
            base_doc_count = state.document_count
            base_passage_count = state.passage_count

        staged: list[tuple[str, str, str, bytes, tuple[Passage, ...]]] = []
        skipped_duplicates: list[str] = []
        errors: list[IngestItemError] = []

        for uploaded in files:
            safe_name = _sanitize_filename(uploaded.file_name)
            content = uploaded.content
            if len(content) > max_upload_bytes:
                errors.append(
                    IngestItemError(
                        safe_name,
                        f"file exceeds the {self._settings.MAX_UPLOAD_MB} MB limit.",
                    )
                )
                continue

            digest = hashlib.sha256(content).hexdigest()
            if digest in known_hashes:
                skipped_duplicates.append(safe_name)
                continue

            if projected_docs >= self._settings.MAX_DOCUMENTS_PER_COLLECTION:
                errors.append(
                    IngestItemError(
                        safe_name,
                        f"collection document limit ({self._settings.MAX_DOCUMENTS_PER_COLLECTION}) reached.",
                    )
                )
                continue

            if projected_bytes + len(content) > self._settings.MAX_COLLECTION_BYTES:
                errors.append(
                    IngestItemError(
                        safe_name,
                        f"collection memory limit ({self._settings.MAX_COLLECTION_BYTES} bytes) exceeded.",
                    )
                )
                continue

            display_name = _disambiguate_filename(safe_name, used_names)
            try:
                extracted = extract_passages(
                    content,
                    display_name,
                    max_pages=self._settings.MAX_PDF_PAGES,
                    chunk_words=self._settings.CHUNK_WORDS,
                    overlap_words=self._settings.CHUNK_OVERLAP_WORDS,
                )
            except ValueError as exc:
                errors.append(IngestItemError(safe_name, str(exc)))
                continue

            known_hashes.add(digest)
            used_names.add(display_name)
            projected_bytes += len(content)
            projected_docs += 1
            staged.append((safe_name, display_name, digest, content, tuple(extracted)))

        if not staged:
            return IngestionOutcome(
                added_documents=[],
                skipped_duplicates=skipped_duplicates,
                errors=errors,
                total_documents=base_doc_count,
                total_passages=base_passage_count,
            )

        with state.lock:
            if hasattr(self._store, "ensure_collection_ready"):
                self._store.ensure_collection_ready(state)
            current_used_names = state.used_names
            current_bytes = state.total_bytes
            added_records: list[DocumentRecord] = []
            raw_contents: dict[str, bytes] = {}
            new_passages: list[Passage] = []
            new_passage_doc_ids: dict[str, str] = {}

            for safe_name, display_name, digest, content, extracted_passages in staged:
                if digest in state.indexed_hashes:
                    skipped_duplicates.append(safe_name)
                    continue
                if len(state.documents) + len(added_records) >= self._settings.MAX_DOCUMENTS_PER_COLLECTION:
                    errors.append(
                        IngestItemError(
                            safe_name,
                            f"collection document limit ({self._settings.MAX_DOCUMENTS_PER_COLLECTION}) reached.",
                        )
                    )
                    continue
                if current_bytes + len(content) > self._settings.MAX_COLLECTION_BYTES:
                    errors.append(
                        IngestItemError(
                            safe_name,
                            f"collection memory limit ({self._settings.MAX_COLLECTION_BYTES} bytes) exceeded.",
                        )
                    )
                    continue

                final_name = (
                    display_name
                    if display_name not in current_used_names
                    else _disambiguate_filename(safe_name, current_used_names)
                )
                final_passages = (
                    extracted_passages
                    if final_name == display_name
                    else _retag_passages(extracted_passages, final_name)
                )

                document_id = str(uuid.uuid4())
                page_count = max((p.page_number for p in final_passages), default=0)
                record = DocumentRecord(
                    document_id=document_id,
                    file_name=final_name,
                    original_name=safe_name,
                    sha256=digest,
                    page_count=page_count,
                    size_bytes=len(content),
                    raw_bytes=content,
                    passages=final_passages,
                    created_at=time.time(),
                )
                current_used_names.add(final_name)
                current_bytes += len(content)
                added_records.append(record)
                raw_contents[document_id] = content
                new_passages.extend(final_passages)
                for passage in final_passages:
                    new_passage_doc_ids[passage.passage_id] = document_id

            if not added_records:
                return IngestionOutcome(
                    added_documents=[],
                    skipped_duplicates=skipped_duplicates,
                    errors=errors,
                    total_documents=state.document_count,
                    total_passages=state.passage_count,
                )

            combined_passages = list(state.passages) + new_passages
            try:
                indexes = retrieval.build_indexes(combined_passages)
            except Exception as exc:
                raise IndexBuildError(f"Could not build embeddings: {type(exc).__name__}: {exc}") from exc

            if hasattr(self._store, "persist_documents"):
                self._store.persist_documents(state, added_records, raw_contents)

            for record in added_records:
                state.documents[record.document_id] = record
                state.indexed_hashes.add(record.sha256)
            state.passages = combined_passages
            state.passage_document_ids.update(new_passage_doc_ids)
            state.total_bytes = current_bytes
            state.semantic_index = indexes.semantic_index
            state.lexical_index = indexes.lexical_index
            state.bm25_index = indexes.bm25_index

            duration_ms = round((time.monotonic() - started_at) * 1000, 1)
            logger.info(
                "Ingested collection=%s added_docs=%d added_passages=%d skipped=%d errors=%d total_docs=%d total_passages=%d duration_ms=%.1f",
                collection_id,
                len(added_records),
                len(new_passages),
                len(skipped_duplicates),
                len(errors),
                state.document_count,
                state.passage_count,
                duration_ms,
            )

            return IngestionOutcome(
                added_documents=added_records,
                skipped_duplicates=skipped_duplicates,
                errors=errors,
                total_documents=state.document_count,
                total_passages=state.passage_count,
            )

    def delete_document(self, collection_id: str, token: str, document_id: str) -> tuple[int, int]:
        """Remove a document from the collection and rebuild indexes without losing state on error."""
        retrieval = self._require_retrieval()
        started_at = time.monotonic()
        state = self._store.get_collection(collection_id, token)
        with state.lock:
            if hasattr(self._store, "ensure_collection_ready"):
                self._store.ensure_collection_ready(state)
            target = state.documents.get(document_id)
            if target is None:
                raise DocumentNotFoundError("Document not found")

            remaining_docs = {
                doc_id: doc for doc_id, doc in state.documents.items() if doc_id != document_id
            }
            remaining_passages: list[Passage] = []
            remaining_passage_doc_ids: dict[str, str] = {}
            remaining_hashes: set[str] = set()
            remaining_bytes = 0
            for doc_id, doc in remaining_docs.items():
                remaining_hashes.add(doc.sha256)
                remaining_bytes += doc.size_bytes
                remaining_passages.extend(doc.passages)
                for passage in doc.passages:
                    remaining_passage_doc_ids[passage.passage_id] = doc_id

            try:
                indexes = retrieval.build_indexes(remaining_passages)
            except Exception as exc:
                raise IndexBuildError(f"Could not rebuild indexes: {type(exc).__name__}: {exc}") from exc

            removed_storage_key: str | None = None
            if hasattr(self._store, "delete_document_record"):
                removed_storage_key = self._store.delete_document_record(state, document_id)

            state.documents = remaining_docs
            state.passages = remaining_passages
            state.passage_document_ids = remaining_passage_doc_ids
            state.indexed_hashes = remaining_hashes
            state.total_bytes = remaining_bytes
            state.semantic_index = indexes.semantic_index
            state.lexical_index = indexes.lexical_index
            state.bm25_index = indexes.bm25_index
            if hasattr(self._store, "delete_document_file"):
                self._store.delete_document_file(removed_storage_key)
            duration_ms = round((time.monotonic() - started_at) * 1000, 1)
            logger.info(
                "Deleted document=%s collection=%s remaining_docs=%d remaining_passages=%d duration_ms=%.1f",
                document_id,
                collection_id,
                state.document_count,
                state.passage_count,
                duration_ms,
            )
            return state.document_count, state.passage_count

    def get_document_file(self, collection_id: str, token: str, document_id: str) -> tuple[str, bytes]:
        """Return (display_filename, raw_pdf_bytes) for an indexed document."""
        state = self._store.get_collection(collection_id, token)
        with state.lock:
            doc = state.documents.get(document_id)
            if doc is None:
                raise DocumentNotFoundError("Document not found")
            if hasattr(self._store, "read_document_bytes"):
                raw_bytes = self._store.read_document_bytes(
                    state,
                    document_id,
                    retrieval=self._retrieval,
                )
            else:
                raw_bytes = doc.raw_bytes
            return doc.file_name, raw_bytes

    def render_page_preview(
        self,
        collection_id: str,
        token: str,
        document_id: str,
        page_number: int,
        *,
        excerpt: str = "",
        dark: bool = False,
    ) -> tuple[bytes, bool]:
        """Render a PNG preview of the requested PDF page with optional excerpt highlighting."""
        if page_number < 1:
            raise PageNotFoundError("Page number must be at least 1")
        _file_name, raw_bytes = self.get_document_file(collection_id, token, document_id)
        try:
            return source_preview(raw_bytes, page_number, excerpt, dark)
        except IndexError as exc:
            raise PageNotFoundError(f"Page {page_number} is out of range") from exc
        except Exception as exc:
            if hasattr(self._store, "quarantine_document"):
                state = self._store.get_collection(collection_id, token)
                self._store.quarantine_document(
                    state,
                    document_id,
                    reason="corrupt_pdf",
                    retrieval=self._retrieval,
                )
                raise DocumentNotFoundError("Document not found") from exc
            raise
