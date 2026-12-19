"""FastAPI persistence, startup recovery, readiness gating, and crash-consistency API tests."""
from pathlib import Path
import tempfile
import threading
import time
import unittest

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from tests.test_api import _FakeApiEmbedder, _make_pdf


class ApiPersistenceAndRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self._apps = []

    def tearDown(self) -> None:
        for app in reversed(self._apps):
            app.state.store.close()

    def _settings(self, **overrides) -> Settings:
        return Settings(
            _env_file=None,
            DOCUMIND_DATA_DIR=Path(self._tmpdir.name) / "data",
            **overrides,
        )

    def _wait_for_ready(self, client: TestClient, expected_status: int = 200, timeout: float = 5.0):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            last = client.get("/api/v1/health/ready")
            if last.status_code == expected_status:
                return last
            time.sleep(0.02)
        self.fail(f"Timed out waiting for readiness={expected_status}; last={last.status_code if last else None} {last.json() if last else None}")

    def test_restart_recovery_readiness_gating_search_download_preview_and_deletions(self):
        settings = self._settings()
        embedder1 = _FakeApiEmbedder()
        app1 = create_app(settings=settings, model=embedder1)
        self._apps.append(app1)

        pdf_a = _make_pdf(["A heuristic is a practical rule of thumb that speeds up problem solving."])
        pdf_b = _make_pdf(["DMB stands for Dehazing Mamba Block used in image restoration."])

        with TestClient(app1) as client1:
            created = client1.post("/api/v1/collections")
            self.assertEqual(created.status_code, 201)
            cid = created.json()["collection_id"]
            token = created.json()["collection_token"]
            headers = {"X-Collection-Token": token}

            ing = client1.post(
                f"/api/v1/collections/{cid}/documents",
                headers=headers,
                files=[
                    ("files", ("heuristics.pdf", pdf_a, "application/pdf")),
                    ("files", ("dmb.pdf", pdf_b, "application/pdf")),
                ],
            )
            self.assertEqual(ing.status_code, 200)
            added = ing.json()["added_documents"]
            self.assertEqual(len(added), 2)
            doc_a_id, doc_b_id = added[0]["document_id"], added[1]["document_id"]
        app1.state.store.close()

        # Restart 1: slow model loader verifies liveness 200, readiness 503, and doc access before ready.
        gate = threading.Event()
        embedder2 = _FakeApiEmbedder()

        def slow_loader(_settings: Settings):
            gate.wait(timeout=5)
            return embedder2

        app2 = create_app(settings=settings, model_loader=slow_loader)
        self._apps.append(app2)

        with TestClient(app2) as client2:
            self.assertEqual(client2.get("/api/v1/health/live").status_code, 200)
            ready_initial = client2.get("/api/v1/health/ready")
            self.assertEqual(ready_initial.status_code, 503)
            self.assertFalse(ready_initial.json()["model_loaded"])
            self.assertIn(ready_initial.json()["recovery_status"], ("pending", "recovering"))

            # Collection metadata, download, and preview still succeed without embedding model.
            summary = client2.get(f"/api/v1/collections/{cid}", headers=headers)
            self.assertEqual(summary.status_code, 200)
            self.assertEqual(summary.json()["document_count"], 2)
            self.assertGreaterEqual(summary.json()["passage_count"], 2)

            dl = client2.get(f"/api/v1/collections/{cid}/documents/{doc_a_id}/download", headers=headers)
            self.assertEqual(dl.status_code, 200)
            self.assertEqual(dl.content, pdf_a)

            preview = client2.get(
                f"/api/v1/collections/{cid}/documents/{doc_a_id}/preview/1?excerpt=heuristic",
                headers=headers,
            )
            self.assertEqual(preview.status_code, 200)
            self.assertTrue(preview.content.startswith(b"\x89PNG"))

            # Wrong token still rejected cleanly after restart.
            self.assertEqual(
                client2.get(f"/api/v1/collections/{cid}", headers={"X-Collection-Token": "bad"}).status_code,
                401,
            )

            # Release model load gate -> recovery completes and readiness becomes 200.
            gate.set()
            ready_ok = self._wait_for_ready(client2, expected_status=200)
            body_ok = ready_ok.json()
            self.assertEqual(body_ok["status"], "ready")
            self.assertTrue(body_ok["model_loaded"])
            self.assertEqual(body_ok["recovery_status"], "ready")
            self.assertEqual(body_ok["recovered_collections"], 1)
            self.assertEqual(body_ok["failed_collections"], 0)

            search = client2.post(
                f"/api/v1/collections/{cid}/search",
                headers=headers,
                json={"query": "What is DMB?", "k": 3, "methods": ["semantic", "tfidf", "bm25", "hybrid"]},
            )
            self.assertEqual(search.status_code, 200)
            for method in ("semantic", "tfidf", "bm25", "hybrid"):
                self.assertGreaterEqual(len(search.json()["results"][method]), 1)
                self.assertEqual(search.json()["results"][method][0]["document_id"], doc_b_id)

            ev = client2.post(
                f"/api/v1/collections/{cid}/evaluate",
                headers=headers,
                json={
                    "k": 3,
                    "examples": [{"query": "What is DMB?", "relevant": [{"file": "dmb.pdf", "page": 1}]}],
                },
            )
            self.assertEqual(ev.status_code, 200)
            self.assertEqual(ev.json()["metrics"]["bm25"]["mrr"], 1.0)

            # Delete doc_a and ensure deletion persists across Restart 2.
            del_doc = client2.delete(f"/api/v1/collections/{cid}/documents/{doc_a_id}", headers=headers)
            self.assertEqual(del_doc.status_code, 200)
            self.assertEqual(del_doc.json()["total_documents"], 1)
        app2.state.store.close()

        app3 = create_app(settings=settings, model=_FakeApiEmbedder())
        self._apps.append(app3)
        with TestClient(app3) as client3:
            self._wait_for_ready(client3, expected_status=200)
            listing = client3.get(f"/api/v1/collections/{cid}/documents", headers=headers)
            self.assertEqual(listing.status_code, 200)
            self.assertEqual([d["document_id"] for d in listing.json()["documents"]], [doc_b_id])

            # Delete whole collection and confirm it remains gone across Restart 3.
            self.assertEqual(client3.delete(f"/api/v1/collections/{cid}", headers=headers).status_code, 204)
        app3.state.store.close()

        app4 = create_app(settings=settings, model=_FakeApiEmbedder())
        self._apps.append(app4)
        with TestClient(app4) as client4:
            self._wait_for_ready(client4, expected_status=200)
            self.assertEqual(client4.get(f"/api/v1/collections/{cid}", headers=headers).status_code, 404)

    def test_recovery_failure_blocks_readiness_and_recovers_on_retry(self):
        settings = self._settings()
        app1 = create_app(settings=settings, model=_FakeApiEmbedder())
        self._apps.append(app1)
        with TestClient(app1) as client1:
            created = client1.post("/api/v1/collections").json()
            cid = created["collection_id"]
            headers = {"X-Collection-Token": created["collection_token"]}
            client1.post(
                f"/api/v1/collections/{cid}/documents",
                headers=headers,
                files=[("files", ("doc.pdf", _make_pdf(["Collection recovery readiness test."]), "application/pdf"))],
            )
        app1.state.store.close()

        failing_embedder = _FakeApiEmbedder()
        failing_embedder.fail_on_encode = True
        app2 = create_app(settings=settings, model=failing_embedder)
        self._apps.append(app2)

        with TestClient(app2) as client2:
            # Wait until recovery worker transitions to failed.
            deadline = time.monotonic() + 5.0
            last = None
            while time.monotonic() < deadline:
                last = client2.get("/api/v1/health/ready")
                if last.json()["recovery_status"] == "failed":
                    break
                time.sleep(0.02)
            self.assertEqual(last.status_code, 503)
            self.assertTrue(last.json()["model_loaded"])
            self.assertEqual(last.json()["status"], "not_ready")
            self.assertEqual(last.json()["failed_collections"], 1)

            # Searching an unrecovered collection returns 503, never false empty results.
            search_blocked = client2.post(
                f"/api/v1/collections/{cid}/search",
                headers=headers,
                json={"query": "recovery", "k": 3},
            )
            self.assertEqual(search_blocked.status_code, 503)
            self.assertEqual(search_blocked.json()["code"], "COLLECTION_RECOVERY_FAILED")

            # Clear embedder failure and retry via POST /health/retry -> transitions to ready 200.
            failing_embedder.fail_on_encode = False
            retry_resp = client2.post("/api/v1/health/retry")
            self.assertIn(retry_resp.status_code, (200, 202))
            self._wait_for_ready(client2, expected_status=200)

            search_ok = client2.post(
                f"/api/v1/collections/{cid}/search",
                headers=headers,
                json={"query": "recovery", "k": 3},
            )
            self.assertEqual(search_ok.status_code, 200)
            self.assertEqual(len(search_ok.json()["results"]["hybrid"]), 1)

    def test_corrupt_pdf_quarantined_during_api_recovery_without_blocking_healthy_docs(self):
        settings = self._settings()
        app1 = create_app(settings=settings, model=_FakeApiEmbedder())
        self._apps.append(app1)
        with TestClient(app1) as client1:
            created = client1.post("/api/v1/collections").json()
            cid = created["collection_id"]
            headers = {"X-Collection-Token": created["collection_token"]}
            ing = client1.post(
                f"/api/v1/collections/{cid}/documents",
                headers=headers,
                files=[
                    ("files", ("good.pdf", _make_pdf(["Healthy heuristic document."]), "application/pdf")),
                    ("files", ("bad.pdf", _make_pdf(["Corrupted before restart."]), "application/pdf")),
                ],
            ).json()["added_documents"]
            bad_id = ing[1]["document_id"]
        app1.state.store.close()

        # Corrupt second file on disk before restart.
        corrupt_file = settings.DOCUMIND_DOCUMENTS_DIR / cid / f"{bad_id}.pdf"
        corrupt_file.write_bytes(b"corrupted-data")

        app2 = create_app(settings=settings, model=_FakeApiEmbedder())
        self._apps.append(app2)
        with TestClient(app2) as client2:
            ready = self._wait_for_ready(client2, expected_status=200).json()
            self.assertEqual(ready["quarantined_documents"], 1)
            self.assertEqual(ready["failed_collections"], 0)
            listing = client2.get(f"/api/v1/collections/{cid}/documents", headers=headers).json()["documents"]
            self.assertEqual([d["file_name"] for d in listing], ["good.pdf"])
            self.assertEqual(
                client2.get(f"/api/v1/collections/{cid}/documents/{bad_id}/download", headers=headers).status_code,
                404,
            )


if __name__ == "__main__":
    unittest.main()
