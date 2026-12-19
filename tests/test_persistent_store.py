"""Focused tests for SQLite metadata, persistent file storage, crash consistency, and recovery."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from backend.config import Settings
from backend.services.evaluation import EvaluationService
from backend.services.ingestion import IngestionService, UploadedFileData
from backend.services.retrieval import RetrievalService
from backend.store.files import DocumentFileStore
from backend.store.memory import (
    CollectionNotFoundError,
    CollectionRecoveryError,
    DocumentNotFoundError,
    InvalidCollectionTokenError,
    StoragePersistenceError,
)
from backend.store.persistent import PersistentCollectionStore
from tests.test_services import _FakeEmbedder, _make_pdf


class _ManualWallClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class PersistentStoreTests(unittest.TestCase):
    def _settings(self, tmpdir: str, **overrides) -> Settings:
        return Settings(
            _env_file=None,
            DOCUMIND_DATA_DIR=Path(tmpdir) / "data",
            **overrides,
        )

    def test_collection_and_document_survive_restart_and_recover_indexes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            clock = _ManualWallClock()
            settings = self._settings(tmpdir)
            model = _FakeEmbedder()

            store1 = PersistentCollectionStore(settings, clock=clock)
            try:
                retrieval1 = RetrievalService(store1, model, settings)
                ingestion1 = IngestionService(settings, store1, retrieval1)
                state1, token = store1.create_collection()
                cid = state1.collection_id

                pdf_a = _make_pdf(["A heuristic is a practical rule of thumb in search."])
                pdf_b = _make_pdf(["DMB stands for Dehazing Mamba Block for haze removal."])
                outcome = ingestion1.ingest(
                    cid,
                    token,
                    [
                        UploadedFileData("../../unsafe/notes.pdf", pdf_a),
                        UploadedFileData("notes.pdf", pdf_b),
                    ],
                )
                self.assertEqual(len(outcome.added_documents), 2)
                doc_a, doc_b = outcome.added_documents
                self.assertEqual(doc_a.file_name, "notes.pdf")
                self.assertEqual(doc_b.file_name, "notes (2).pdf")
                self.assertEqual(doc_a.raw_bytes, b"")
                self.assertIsNotNone(doc_a.storage_key)

                # Token hash stored in SQLite must never equal plaintext token.
                conn = sqlite3.connect(str(settings.DOCUMIND_DATABASE_PATH))
                try:
                    row = conn.execute(
                        "SELECT token_hash, document_count FROM collections WHERE collection_id = ?",
                        (cid,),
                    ).fetchone()
                    self.assertIsNotNone(row)
                    self.assertNotEqual(row[0], token)
                    self.assertEqual(row[0], state1.token_hash)
                    self.assertEqual(row[1], 2)
                finally:
                    conn.close()
            finally:
                store1.close()

            # Simulate backend restart
            clock.advance(10.0)
            store2 = PersistentCollectionStore(settings, clock=clock)
            try:
                retrieval2 = RetrievalService(store2, model, settings)
                ingestion2 = IngestionService(settings, store2, retrieval2)
                eval2 = EvaluationService(store2, settings)

                # Before recovery finishes, download and preview work, but search blocks with CollectionRecoveryError.
                downloaded_name, downloaded_bytes = ingestion2.get_document_file(cid, token, doc_a.document_id)
                self.assertEqual(downloaded_name, "notes.pdf")
                self.assertEqual(downloaded_bytes, pdf_a)
                png_bytes, highlighted = ingestion2.render_page_preview(
                    cid, token, doc_a.document_id, 1, excerpt="heuristic"
                )
                self.assertTrue(png_bytes.startswith(b"\x89PNG"))
                self.assertTrue(highlighted)

                with self.assertRaises(CollectionRecoveryError):
                    retrieval2.search(cid, token, "heuristic", k=2, methods=("hybrid",))

                # Wrong token is still rejected after restart.
                with self.assertRaises(InvalidCollectionTokenError):
                    store2.get_collection(cid, "wrong-token")

                report = store2.recover_collections(retrieval2)
                self.assertEqual(report.recovered_collections, 1)
                self.assertEqual(report.recovered_documents, 2)
                self.assertEqual(report.quarantined_documents, 0)
                self.assertEqual(report.failed_collections, 0)

                hits = retrieval2.search(
                    cid,
                    token,
                    "What is DMB?",
                    k=2,
                    methods=("semantic", "tfidf", "bm25", "hybrid"),
                )
                for method in ("semantic", "tfidf", "bm25", "hybrid"):
                    self.assertGreaterEqual(len(hits[method]), 1)
                    self.assertEqual(hits[method][0].document_id, doc_b.document_id)

                metrics = eval2.evaluate(
                    cid,
                    token,
                    [{"query": "What is DMB?", "relevant": [{"file": "notes (2).pdf", "page": 1}]}],
                    k=2,
                )
                self.assertEqual(metrics["hybrid"]["precision_at_k"], 0.5)
                self.assertEqual(metrics["bm25"]["mrr"], 1.0)
            finally:
                store2.close()

    def test_document_and_collection_deletions_persist_across_restart(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = self._settings(tmpdir)
            model = _FakeEmbedder()

            store1 = PersistentCollectionStore(settings)
            try:
                retrieval1 = RetrievalService(store1, model, settings)
                ingestion1 = IngestionService(settings, store1, retrieval1)
                state, token = store1.create_collection()
                cid = state.collection_id
                outcome = ingestion1.ingest(
                    cid,
                    token,
                    [
                        UploadedFileData("one.pdf", _make_pdf(["First document text about entropy."])),
                        UploadedFileData("two.pdf", _make_pdf(["Second document text about heuristic."])),
                    ],
                )
                doc1, doc2 = outcome.added_documents
                remaining_docs, _ = ingestion1.delete_document(cid, token, doc1.document_id)
                self.assertEqual(remaining_docs, 1)
                self.assertFalse(store1._files.exists(doc1.storage_key))
                self.assertTrue(store1._files.exists(doc2.storage_key))
            finally:
                store1.close()

            store2 = PersistentCollectionStore(settings)
            try:
                retrieval2 = RetrievalService(store2, model, settings)
                store2.recover_collections(retrieval2)
                state2 = store2.get_collection(cid, token)
                self.assertEqual(list(state2.documents.keys()), [doc2.document_id])
                hits = retrieval2.search(cid, token, "entropy", k=2, methods=("bm25",))
                self.assertEqual(hits["bm25"], [])

                store2.delete_collection(cid, token)
                self.assertFalse((settings.DOCUMIND_DOCUMENTS_DIR / cid).exists())
            finally:
                store2.close()

            store3 = PersistentCollectionStore(settings)
            try:
                with self.assertRaises(CollectionNotFoundError):
                    store3.get_collection(cid, token)
            finally:
                store3.close()

    def test_sliding_ttl_throttling_and_expiry_across_restart(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            clock = _ManualWallClock(start=1000.0)
            settings = self._settings(
                tmpdir,
                COLLECTION_TTL_SECONDS=60,
                TTL_PERSIST_INTERVAL_SECONDS=25.0,
            )

            store1 = PersistentCollectionStore(settings, clock=clock)
            try:
                state, token = store1.create_collection()
                cid = state.collection_id
                initial_expires = state.expires_at

                # Small advance < TTL_PERSIST_INTERVAL_SECONDS refreshes memory, throttles DB write.
                clock.advance(10.0)
                store1.get_collection(cid, token)
                row_throttled = store1._sqlite.get_collection_row(cid)
                self.assertEqual(row_throttled.expires_at, initial_expires)
                self.assertGreater(state.expires_at, initial_expires)

                # Advance past throttle interval persists updated TTL to SQLite.
                clock.advance(20.0)  # +30s from creation
                store1.get_collection(cid, token)
                row_persisted = store1._sqlite.get_collection_row(cid)
                self.assertEqual(row_persisted.expires_at, clock.now + 60.0)
            finally:
                store1.close()

            # Restart within extended TTL -> still alive.
            clock.advance(45.0)
            store2 = PersistentCollectionStore(settings, clock=clock)
            try:
                self.assertEqual(store2.active_collection_count(), 1)
                store2.get_collection(cid, token)
            finally:
                store2.close()

            # Restart after TTL expires -> purged from SQLite and disk.
            clock.advance(61.0)
            store3 = PersistentCollectionStore(settings, clock=clock)
            try:
                self.assertEqual(store3.active_collection_count(), 0)
                self.assertIsNone(store3._sqlite.get_collection_row(cid))
                self.assertFalse((settings.DOCUMIND_DOCUMENTS_DIR / cid).exists())
            finally:
                store3.close()

    def test_missing_and_corrupt_pdfs_quarantined_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = self._settings(tmpdir)
            model = _FakeEmbedder()

            store1 = PersistentCollectionStore(settings)
            try:
                retrieval1 = RetrievalService(store1, model, settings)
                ingestion1 = IngestionService(settings, store1, retrieval1)
                state, token = store1.create_collection()
                cid = state.collection_id
                outcome = ingestion1.ingest(
                    cid,
                    token,
                    [
                        UploadedFileData("healthy.pdf", _make_pdf(["Healthy document on heuristic search."])),
                        UploadedFileData("missing.pdf", _make_pdf(["This file will disappear from disk."])),
                        UploadedFileData("corrupt.pdf", _make_pdf(["This file will be corrupted on disk."])),
                    ],
                )
                doc_healthy, doc_missing, doc_corrupt = outcome.added_documents
            finally:
                store1.close()

            # Simulate missing file and corrupt PDF bytes on disk before restart.
            missing_path = settings.DOCUMIND_DOCUMENTS_DIR / doc_missing.storage_key
            corrupt_path = settings.DOCUMIND_DOCUMENTS_DIR / doc_corrupt.storage_key
            missing_path.unlink()
            corrupt_path.write_bytes(b"NOT-A-VALID-PDF")

            store2 = PersistentCollectionStore(settings)
            try:
                retrieval2 = RetrievalService(store2, model, settings)
                ingestion2 = IngestionService(settings, store2, retrieval2)
                report = store2.recover_collections(retrieval2)
                self.assertEqual(report.recovered_collections, 1)
                self.assertEqual(report.recovered_documents, 1)
                self.assertEqual(report.quarantined_documents, 2)
                self.assertEqual(report.failed_collections, 0)

                state2 = store2.get_collection(cid, token)
                self.assertEqual(list(state2.documents.keys()), [doc_healthy.document_id])

                quarantined = store2.list_quarantined_documents(cid)
                reasons = {q.document_id: q.status_reason for q in quarantined}
                self.assertEqual(
                    reasons,
                    {
                        doc_missing.document_id: "missing_file",
                        doc_corrupt.document_id: "corrupt_pdf",
                    },
                )
                self.assertTrue(store2._files.quarantine_exists(doc_corrupt.storage_key))
                self.assertFalse(corrupt_path.exists())

                row = store2._sqlite.get_collection_row(cid)
                self.assertEqual(row.document_count, 1)

                with self.assertRaises(DocumentNotFoundError):
                    ingestion2.get_document_file(cid, token, doc_missing.document_id)

                hits = retrieval2.search(cid, token, "heuristic", k=3, methods=("hybrid",))
                self.assertEqual(len(hits["hybrid"]), 1)
                self.assertEqual(hits["hybrid"][0].document_id, doc_healthy.document_id)
            finally:
                store2.close()

    def test_runtime_corrupt_or_missing_pdf_quarantined_on_access(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = self._settings(tmpdir)
            model = _FakeEmbedder()
            store = PersistentCollectionStore(settings)
            try:
                retrieval = RetrievalService(store, model, settings)
                ingestion = IngestionService(settings, store, retrieval)
                state, token = store.create_collection()
                doc = ingestion.ingest(
                    state.collection_id,
                    token,
                    [UploadedFileData("runtime.pdf", _make_pdf(["Runtime availability test document."]))],
                ).added_documents[0]

                # Corrupt file after ingestion
                (settings.DOCUMIND_DOCUMENTS_DIR / doc.storage_key).write_bytes(b"%PDF-broken")
                with self.assertRaises(DocumentNotFoundError):
                    ingestion.render_page_preview(state.collection_id, token, doc.document_id, 1)
                quarantined = store.list_quarantined_documents(state.collection_id)
                self.assertEqual(len(quarantined), 1)
                self.assertEqual(quarantined[0].status_reason, "corrupt_pdf")
                self.assertEqual(state.document_count, 0)
            finally:
                store.close()

    def test_recovery_failure_is_observable_and_retryable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = self._settings(tmpdir)
            model = _FakeEmbedder()
            store1 = PersistentCollectionStore(settings)
            try:
                retrieval1 = RetrievalService(store1, model, settings)
                ingestion1 = IngestionService(settings, store1, retrieval1)
                state, token = store1.create_collection()
                cid = state.collection_id
                ingestion1.ingest(
                    cid,
                    token,
                    [UploadedFileData("doc.pdf", _make_pdf(["Persistent recovery failure test."]))],
                )
            finally:
                store1.close()

            store2 = PersistentCollectionStore(settings)
            try:
                model.fail_on_encode = True
                retrieval2 = RetrievalService(store2, model, settings)
                failed_report = store2.recover_collections(retrieval2)
                self.assertEqual(failed_report.failed_collections, 1)
                self.assertIsNotNone(failed_report.error)
                state2 = store2.get_collection(cid, token)
                self.assertEqual(state2.recovery_state, "failed")
                with self.assertRaises(CollectionRecoveryError):
                    retrieval2.search(cid, token, "recovery", k=2)

                # Retry once embedder works again
                model.fail_on_encode = False
                ok_report = store2.recover_collections(retrieval2)
                self.assertEqual(ok_report.recovered_collections, 1)
                self.assertEqual(ok_report.failed_collections, 0)
                hits = retrieval2.search(cid, token, "recovery", k=2, methods=("bm25",))
                self.assertEqual(len(hits["bm25"]), 1)
            finally:
                store2.close()

    def test_crash_reconciliation_and_sqlite_rollback_cleanup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = self._settings(tmpdir)
            model = _FakeEmbedder()
            store1 = PersistentCollectionStore(settings)
            try:
                retrieval1 = RetrievalService(store1, model, settings)
                ingestion1 = IngestionService(settings, store1, retrieval1)
                state, token = store1.create_collection()
                cid = state.collection_id
                good_doc = ingestion1.ingest(
                    cid,
                    token,
                    [UploadedFileData("good.pdf", _make_pdf(["Valid committed document."]))],
                ).added_documents[0]

                # Simulate SQLite commit failure during second upload -> written files must roll back.
                with patch.object(
                    store1._sqlite,
                    "insert_documents_and_touch_collection",
                    side_effect=RuntimeError("simulated sqlite failure"),
                ):
                    with self.assertRaises(StoragePersistenceError):
                        ingestion1.ingest(
                            cid,
                            token,
                            [UploadedFileData("badcommit.pdf", _make_pdf(["Should roll back cleanly."]))],
                        )
                self.assertEqual(list(state.documents.keys()), [good_doc.document_id])
                collection_dir = settings.DOCUMIND_DOCUMENTS_DIR / cid
                self.assertEqual([p.name for p in collection_dir.iterdir()], [f"{good_doc.document_id}.pdf"])

                # Simulate leftover .tmp, uncommitted PDF file, and orphan dir from interrupted operations.
                (collection_dir / ".tmp-crash.pdf").write_bytes(b"partial")
                (collection_dir / "00000000-0000-4000-8000-000000000001.pdf").write_bytes(b"uncommitted")
                orphan_dir = settings.DOCUMIND_DOCUMENTS_DIR / "00000000-0000-4000-8000-000000000099"
                orphan_dir.mkdir(parents=True, exist_ok=True)
                (orphan_dir / "00000000-0000-4000-8000-000000000098.pdf").write_bytes(b"orphan")
            finally:
                store1.close()

            # Restart reconciles everything idempotently.
            store2 = PersistentCollectionStore(settings)
            try:
                self.assertEqual(store2.last_reconciliation.tmp_removed, 1)
                self.assertEqual(store2.last_reconciliation.orphan_files_removed, 1)
                self.assertEqual(store2.last_reconciliation.orphan_dirs_removed, 1)
                # Calling cleanup_expired again is idempotent.
                self.assertEqual(store2.cleanup_expired(), 0)
            finally:
                store2.close()

    def test_file_store_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = DocumentFileStore(Path(tmpdir) / "docs")
            for bad_key in ("../escape.pdf", "abc/../../escape.pdf", "/etc/passwd", "not-a-uuid/file.pdf"):
                with self.assertRaises(ValueError):
                    files.read_pdf(bad_key)

    def test_concurrent_ingest_search_and_delete_stay_consistent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            settings = self._settings(tmpdir)
            model = _FakeEmbedder()
            store = PersistentCollectionStore(settings)
            try:
                retrieval = RetrievalService(store, model, settings)
                ingestion = IngestionService(settings, store, retrieval)
                state, token = store.create_collection()
                cid = state.collection_id
                seed = ingestion.ingest(
                    cid,
                    token,
                    [UploadedFileData("seed.pdf", _make_pdf(["Seed heuristic baseline passage."]))],
                ).added_documents[0]

                def worker(idx: int) -> None:
                    pdf = _make_pdf([f"Concurrent upload document {idx} discussing heuristic search."])
                    outcome = ingestion.ingest(cid, token, [UploadedFileData(f"u{idx}.pdf", pdf)])
                    hits = retrieval.search(cid, token, "heuristic", k=3, methods=("hybrid",))
                    self.assertGreaterEqual(len(hits["hybrid"]), 1)
                    if outcome.added_documents and idx % 2 == 0:
                        ingestion.delete_document(cid, token, outcome.added_documents[0].document_id)

                with ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(worker, range(6)))

                row = store._sqlite.get_collection_row(cid)
                self.assertEqual(row.document_count, state.document_count)
                self.assertIn(seed.document_id, state.documents)
                # Expected surviving docs: seed + odd indices 1, 3, 5 = 4 docs
                self.assertEqual(state.document_count, 4)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
