"""Safe persistent PDF file storage with atomic writes and idempotent reconciliation."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile


logger = logging.getLogger("documind.store.files")

_SAFE_SEGMENT_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_SAFE_STORAGE_KEY_RE = re.compile(
    r"^([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})/"
    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\.pdf)$"
)
_QUARANTINE_DIRNAME = "_quarantine"


@dataclass(frozen=True)
class ReconciliationReport:
    """Summary counts from idempotent disk reconciliation."""

    tmp_removed: int = 0
    orphan_files_removed: int = 0
    orphan_dirs_removed: int = 0


class DocumentFileStore:
    """Stores PDF binaries on disk using generated UUID storage keys."""

    def __init__(self, documents_dir: Path) -> None:
        self._root = Path(documents_dir)
        self._quarantine_root = self._root / _QUARANTINE_DIRNAME

    def initialize(self) -> None:
        """Ensure base storage directories exist."""
        self._root.mkdir(parents=True, exist_ok=True)
        self._quarantine_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def build_storage_key(collection_id: str, document_id: str) -> str:
        if not _SAFE_SEGMENT_RE.fullmatch(collection_id):
            raise ValueError("Invalid collection identifier")
        if not _SAFE_SEGMENT_RE.fullmatch(document_id):
            raise ValueError("Invalid document identifier")
        return f"{collection_id}/{document_id}.pdf"

    def _resolve_under(self, base_dir: Path, storage_key: str) -> Path:
        if not _SAFE_STORAGE_KEY_RE.fullmatch(storage_key):
            raise ValueError("Invalid storage key")
        resolved_base = base_dir.resolve()
        candidate = (resolved_base / storage_key).resolve()
        try:
            candidate.relative_to(resolved_base)
        except ValueError as exc:
            raise ValueError("Storage path escapes root directory") from exc
        return candidate

    def _resolve_collection_dir(self, base_dir: Path, collection_id: str) -> Path:
        if not _SAFE_SEGMENT_RE.fullmatch(collection_id):
            raise ValueError("Invalid collection identifier")
        resolved_base = base_dir.resolve()
        candidate = (resolved_base / collection_id).resolve()
        try:
            candidate.relative_to(resolved_base)
        except ValueError as exc:
            raise ValueError("Collection directory escapes root directory") from exc
        return candidate

    def write_pdf_atomic(self, collection_id: str, document_id: str, content: bytes) -> str:
        """Write PDF bytes via a temp file + fsync + atomic replace, returning storage_key."""
        self.initialize()
        storage_key = self.build_storage_key(collection_id, document_id)
        final_path = self._resolve_under(self._root, storage_key)
        collection_dir = final_path.parent
        collection_dir.mkdir(parents=True, exist_ok=True)

        fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", suffix=".pdf", dir=str(collection_dir))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, final_path)
            return storage_key
        except BaseException:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def read_pdf(self, storage_key: str) -> bytes:
        """Read stored PDF bytes for a validated storage_key."""
        target = self._resolve_under(self._root, storage_key)
        if not target.is_file():
            raise FileNotFoundError("Stored PDF document is missing")
        return target.read_bytes()

    def exists(self, storage_key: str) -> bool:
        target = self._resolve_under(self._root, storage_key)
        return target.is_file()

    def quarantine_exists(self, storage_key: str) -> bool:
        target = self._resolve_under(self._quarantine_root, storage_key)
        return target.is_file()

    def delete_file(self, storage_key: str) -> None:
        """Delete a single active or quarantined PDF file idempotently."""
        for base_dir in (self._root, self._quarantine_root):
            target = self._resolve_under(base_dir, storage_key)
            if target.exists():
                target.unlink(missing_ok=True)
            parent = target.parent
            if parent.is_dir():
                try:
                    if not any(parent.iterdir()):
                        parent.rmdir()
                except OSError:
                    pass

    def delete_collection_dir(self, collection_id: str) -> None:
        """Remove a collection's active and quarantined file directories idempotently."""
        for base_dir in (self._root, self._quarantine_root):
            collection_dir = self._resolve_collection_dir(base_dir, collection_id)
            if collection_dir.exists():
                shutil.rmtree(collection_dir, ignore_errors=False)

    def quarantine_file(self, storage_key: str) -> bool:
        """Move a corrupted/unusable file into _quarantine/ idempotently."""
        source = self._resolve_under(self._root, storage_key)
        if not source.is_file():
            return False
        dest = self._resolve_under(self._quarantine_root, storage_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, dest)
        parent = source.parent
        if parent.is_dir():
            try:
                if not any(parent.iterdir()):
                    parent.rmdir()
            except OSError:
                pass
        return True

    def reconcile(
        self,
        valid_collection_ids: set[str],
        valid_active_keys: set[str],
        quarantine_keys: set[str],
    ) -> ReconciliationReport:
        """Idempotently remove leftover temp files and orphaned files/directories on disk."""
        self.initialize()
        tmp_removed = 0
        orphan_files_removed = 0
        orphan_dirs_removed = 0

        for entry in list(self._root.iterdir()):
            if entry.name == _QUARANTINE_DIRNAME:
                continue
            if entry.is_file() or entry.is_symlink():
                if entry.name.startswith(".tmp-"):
                    tmp_removed += 1
                else:
                    orphan_files_removed += 1
                entry.unlink(missing_ok=True)
                continue
            if not entry.is_dir():
                continue
            cid = entry.name
            if cid not in valid_collection_ids:
                shutil.rmtree(entry, ignore_errors=False)
                orphan_dirs_removed += 1
                continue
            t, f, d = self._reconcile_collection_dir(entry, cid, valid_active_keys)
            tmp_removed += t
            orphan_files_removed += f
            orphan_dirs_removed += d

        if self._quarantine_root.is_dir():
            for entry in list(self._quarantine_root.iterdir()):
                if entry.is_file() or entry.is_symlink():
                    orphan_files_removed += 1
                    entry.unlink(missing_ok=True)
                    continue
                if not entry.is_dir():
                    continue
                cid = entry.name
                if cid not in valid_collection_ids:
                    shutil.rmtree(entry, ignore_errors=False)
                    orphan_dirs_removed += 1
                    continue
                t, f, d = self._reconcile_collection_dir(entry, cid, quarantine_keys)
                tmp_removed += t
                orphan_files_removed += f
                orphan_dirs_removed += d

        return ReconciliationReport(
            tmp_removed=tmp_removed,
            orphan_files_removed=orphan_files_removed,
            orphan_dirs_removed=orphan_dirs_removed,
        )

    @staticmethod
    def _reconcile_collection_dir(
        collection_dir: Path,
        collection_id: str,
        allowed_keys: set[str],
    ) -> tuple[int, int, int]:
        tmp_removed = 0
        orphan_files_removed = 0
        orphan_dirs_removed = 0
        for child in list(collection_dir.iterdir()):
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=False)
                orphan_dirs_removed += 1
                continue
            if child.name.startswith(".tmp-"):
                child.unlink(missing_ok=True)
                tmp_removed += 1
                continue
            key = f"{collection_id}/{child.name}"
            if key not in allowed_keys:
                child.unlink(missing_ok=True)
                orphan_files_removed += 1
        return tmp_removed, orphan_files_removed, orphan_dirs_removed
