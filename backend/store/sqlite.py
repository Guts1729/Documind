"""SQLite metadata store and lightweight schema migration support."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3
import threading
import time


logger = logging.getLogger("documind.store.sqlite")


@dataclass(frozen=True)
class PersistedCollectionRow:
    """Serialized collection header stored in SQLite."""

    collection_id: str
    token_hash: str
    created_at: float
    updated_at: float
    expires_at: float
    document_count: int


@dataclass(frozen=True)
class PersistedDocumentRow:
    """Serialized document metadata stored in SQLite."""

    document_id: str
    collection_id: str
    original_filename: str
    stored_filename: str
    storage_key: str
    file_size: int
    page_count: int
    passage_count: int
    created_at: float
    content_hash: str
    status: str = "active"
    status_reason: str | None = None
    quarantined_at: float | None = None


def _migrate_v1(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS collections (
            collection_id TEXT PRIMARY KEY,
            token_hash TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            expires_at REAL NOT NULL,
            document_count INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_collections_expires_at
        ON collections(expires_at)
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            collection_id TEXT NOT NULL REFERENCES collections(collection_id) ON DELETE CASCADE,
            original_filename TEXT NOT NULL,
            stored_filename TEXT NOT NULL,
            storage_key TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            page_count INTEGER NOT NULL,
            passage_count INTEGER NOT NULL,
            created_at REAL NOT NULL,
            content_hash TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            status_reason TEXT,
            quarantined_at REAL
        )
        """
    )
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_active_filename
        ON documents(collection_id, stored_filename)
        WHERE status = 'active'
        """
    )
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_active_hash
        ON documents(collection_id, content_hash)
        WHERE status = 'active'
        """
    )
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_storage_key
        ON documents(storage_key)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_documents_collection_status
        ON documents(collection_id, status)
        """
    )


_MIGRATIONS: tuple[tuple[int, Callable[[sqlite3.Connection], None]], ...] = (
    (1, _migrate_v1),
)


class SQLiteMetadataStore:
    """Thread-safe SQLite metadata persistence for collections and documents."""

    def __init__(self, database_path: Path) -> None:
        self._db_path = Path(database_path)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    def initialize(self) -> None:
        """Open SQLite connection, configure pragmas, and apply pending migrations."""
        with self._lock:
            if self._conn is not None:
                return
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self._db_path),
                check_same_thread=False,
                timeout=30.0,
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA busy_timeout = 5000")
            self._conn = conn
            self._run_migrations_locked()

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self.initialize()
        assert self._conn is not None
        return self._conn

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._require_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            else:
                conn.execute("COMMIT")

    def _run_migrations_locked(self) -> None:
        assert self._conn is not None
        with self._transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY,
                    applied_at REAL NOT NULL
                )
                """
            )
            row = conn.execute("SELECT COALESCE(MAX(version), 0) AS ver FROM schema_version").fetchone()
            current = int(row["ver"]) if row is not None else 0
            for version, migrator in _MIGRATIONS:
                if version > current:
                    migrator(conn)
                    conn.execute(
                        "INSERT INTO schema_version(version, applied_at) VALUES (?, ?)",
                        (version, time.time()),
                    )
                    logger.info("Applied SQLite schema migration version=%d", version)

    def schema_version(self) -> int:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute("SELECT COALESCE(MAX(version), 0) AS ver FROM schema_version").fetchone()
            return int(row["ver"]) if row is not None else 0

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def insert_collection(
        self,
        collection_id: str,
        token_hash: str,
        created_at: float,
        updated_at: float,
        expires_at: float,
    ) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO collections(
                    collection_id, token_hash, created_at, updated_at, expires_at, document_count
                ) VALUES (?, ?, ?, ?, ?, 0)
                """,
                (collection_id, token_hash, created_at, updated_at, expires_at),
            )

    def list_collections(self) -> list[PersistedCollectionRow]:
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                """
                SELECT collection_id, token_hash, created_at, updated_at, expires_at, document_count
                FROM collections
                ORDER BY created_at ASC
                """
            ).fetchall()
            return [self._row_to_collection(row) for row in rows]

    def get_collection_row(self, collection_id: str) -> PersistedCollectionRow | None:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                """
                SELECT collection_id, token_hash, created_at, updated_at, expires_at, document_count
                FROM collections
                WHERE collection_id = ?
                """,
                (collection_id,),
            ).fetchone()
            return self._row_to_collection(row) if row is not None else None

    def update_collection_ttl(self, collection_id: str, updated_at: float, expires_at: float) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                UPDATE collections
                SET updated_at = ?, expires_at = ?
                WHERE collection_id = ?
                """,
                (updated_at, expires_at, collection_id),
            )

    def delete_collection(self, collection_id: str) -> bool:
        with self._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM collections WHERE collection_id = ?",
                (collection_id,),
            )
            return cur.rowcount > 0

    def purge_expired_collections(self, now: float) -> list[str]:
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT collection_id FROM collections WHERE expires_at <= ?",
                (now,),
            ).fetchall()
            expired_ids = [str(row["collection_id"]) for row in rows]
            if expired_ids:
                conn.execute(
                    "DELETE FROM collections WHERE expires_at <= ?",
                    (now,),
                )
            return expired_ids

    def list_documents(
        self,
        collection_id: str | None = None,
        *,
        include_quarantined: bool = False,
    ) -> list[PersistedDocumentRow]:
        with self._lock:
            conn = self._require_conn()
            clauses: list[str] = []
            params: list[object] = []
            if collection_id is not None:
                clauses.append("collection_id = ?")
                params.append(collection_id)
            if not include_quarantined:
                clauses.append("status = 'active'")
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"""
                SELECT
                    document_id, collection_id, original_filename, stored_filename,
                    storage_key, file_size, page_count, passage_count, created_at,
                    content_hash, status, status_reason, quarantined_at
                FROM documents
                {where_sql}
                ORDER BY created_at ASC, rowid ASC
                """,
                tuple(params),
            ).fetchall()
            return [self._row_to_document(row) for row in rows]

    def list_storage_keys(self, *, status: str | None = None) -> set[str]:
        with self._lock:
            conn = self._require_conn()
            if status is None:
                rows = conn.execute("SELECT storage_key FROM documents").fetchall()
            else:
                rows = conn.execute(
                    "SELECT storage_key FROM documents WHERE status = ?",
                    (status,),
                ).fetchall()
            return {str(row["storage_key"]) for row in rows}

    def insert_documents_and_touch_collection(
        self,
        collection_id: str,
        docs: list[PersistedDocumentRow],
        updated_at: float,
        expires_at: float,
    ) -> None:
        if not docs:
            return
        with self._transaction() as conn:
            for doc in docs:
                conn.execute(
                    """
                    INSERT INTO documents(
                        document_id, collection_id, original_filename, stored_filename,
                        storage_key, file_size, page_count, passage_count, created_at,
                        content_hash, status, status_reason, quarantined_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, NULL)
                    """,
                    (
                        doc.document_id,
                        collection_id,
                        doc.original_filename,
                        doc.stored_filename,
                        doc.storage_key,
                        doc.file_size,
                        doc.page_count,
                        doc.passage_count,
                        doc.created_at,
                        doc.content_hash,
                    ),
                )
            conn.execute(
                """
                UPDATE collections
                SET document_count = (
                        SELECT COUNT(*) FROM documents
                        WHERE collection_id = ? AND status = 'active'
                    ),
                    updated_at = ?,
                    expires_at = ?
                WHERE collection_id = ?
                """,
                (collection_id, updated_at, expires_at, collection_id),
            )

    def delete_document_and_touch_collection(
        self,
        collection_id: str,
        document_id: str,
        updated_at: float,
        expires_at: float,
    ) -> str | None:
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT storage_key FROM documents
                WHERE collection_id = ? AND document_id = ?
                """,
                (collection_id, document_id),
            ).fetchone()
            if row is None:
                return None
            storage_key = str(row["storage_key"])
            conn.execute(
                "DELETE FROM documents WHERE collection_id = ? AND document_id = ?",
                (collection_id, document_id),
            )
            conn.execute(
                """
                UPDATE collections
                SET document_count = (
                        SELECT COUNT(*) FROM documents
                        WHERE collection_id = ? AND status = 'active'
                    ),
                    updated_at = ?,
                    expires_at = ?
                WHERE collection_id = ?
                """,
                (collection_id, updated_at, expires_at, collection_id),
            )
            return storage_key

    def mark_document_quarantined(
        self,
        collection_id: str,
        document_id: str,
        reason: str,
        quarantined_at: float,
    ) -> str | None:
        with self._transaction() as conn:
            row = conn.execute(
                """
                SELECT storage_key FROM documents
                WHERE collection_id = ? AND document_id = ?
                """,
                (collection_id, document_id),
            ).fetchone()
            if row is None:
                return None
            storage_key = str(row["storage_key"])
            conn.execute(
                """
                UPDATE documents
                SET status = 'quarantined',
                    status_reason = ?,
                    quarantined_at = ?
                WHERE collection_id = ? AND document_id = ?
                """,
                (reason, quarantined_at, collection_id, document_id),
            )
            conn.execute(
                """
                UPDATE collections
                SET document_count = (
                        SELECT COUNT(*) FROM documents
                        WHERE collection_id = ? AND status = 'active'
                    ),
                    updated_at = ?
                WHERE collection_id = ?
                """,
                (collection_id, quarantined_at, collection_id),
            )
            return storage_key

    @staticmethod
    def _row_to_collection(row: sqlite3.Row) -> PersistedCollectionRow:
        return PersistedCollectionRow(
            collection_id=str(row["collection_id"]),
            token_hash=str(row["token_hash"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            expires_at=float(row["expires_at"]),
            document_count=int(row["document_count"]),
        )

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> PersistedDocumentRow:
        return PersistedDocumentRow(
            document_id=str(row["document_id"]),
            collection_id=str(row["collection_id"]),
            original_filename=str(row["original_filename"]),
            stored_filename=str(row["stored_filename"]),
            storage_key=str(row["storage_key"]),
            file_size=int(row["file_size"]),
            page_count=int(row["page_count"]),
            passage_count=int(row["passage_count"]),
            created_at=float(row["created_at"]),
            content_hash=str(row["content_hash"]),
            status=str(row["status"]),
            status_reason=str(row["status_reason"]) if row["status_reason"] is not None else None,
            quarantined_at=(
                float(row["quarantined_at"]) if row["quarantined_at"] is not None else None
            ),
        )
