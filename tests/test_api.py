"""FastAPI endpoint tests using unittest and TestClient with a fake embedder."""
from pathlib import Path
import re
import tempfile
import threading
import time
import unittest

from fastapi.testclient import TestClient
import numpy as np
import pymupdf

from backend.config import Settings
from backend.main import create_app


def _make_pdf(pages: list[str]) -> bytes:
    pdf = pymupdf.open()
    try:
        for text in pages:
            page = pdf.new_page(width=595, height=842)
            if text:
                page.insert_text((50, 72), text, fontsize=11)
        return pdf.tobytes()
    finally:
        pdf.close()


class _FakeApiEmbedder:
    _CONCEPTS = (
        ("heuristic", ("heuristic", "heuristics", "rule of thumb")),
        ("entropy", ("entropy", "uncertainty", "probability")),
        ("dmb", ("dmb", "dehazing mamba block", "haze")),
        ("refund", ("refund", "window", "days")),
    )

    def __init__(self) -> None:
        self.fail_on_encode = False

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self.fail_on_encode:
            raise RuntimeError("secret-internal-path C:\\private\\weights.bin failure")
        rows = []
        for text in texts:
            lowered = text.casefold()
            vec = np.zeros(len(self._CONCEPTS) + 1, dtype=np.float32)
            for idx, (_name, terms) in enumerate(self._CONCEPTS):
                vec[idx] = float(sum(len(re.findall(re.escape(term), lowered)) for term in terms))
            if float(np.linalg.norm(vec)) == 0.0:
                vec[-1] = 1.0
            norm = float(np.linalg.norm(vec))
            rows.append(vec / norm)
        return np.vstack(rows)

    def encode_document(self, texts: list[str], **_kwargs) -> np.ndarray:
        return self._encode(texts)

    def encode_query(self, texts: list[str], **_kwargs) -> np.ndarray:
        return self._encode(texts)


class FastApiBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self._app_idx = 0

    def _settings(self, **overrides) -> Settings:
        if "DOCUMIND_DATA_DIR" not in overrides:
            self._app_idx += 1
            overrides["DOCUMIND_DATA_DIR"] = Path(self._tmpdir.name) / f"app_{self._app_idx}"
        return Settings(_env_file=None, **overrides)

    def _create_app(self, **kwargs):
        app = create_app(**kwargs)
        self.addCleanup(app.state.store.close)
        return app

    def _new_client(self, **setting_overrides) -> tuple[TestClient, _FakeApiEmbedder]:
        embedder = _FakeApiEmbedder()
        app = self._create_app(settings=self._settings(**setting_overrides), model=embedder)
        return TestClient(app), embedder

    def _create_collection(self, client: TestClient) -> tuple[str, dict[str, str]]:
        resp = client.post("/api/v1/collections")
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        return data["collection_id"], {"X-Collection-Token": data["collection_token"]}

    def test_health_liveness_nonblocking_and_readiness_lifecycle(self):
        gate = threading.Event()
        embedder = _FakeApiEmbedder()

        def slow_loader(_settings: Settings):
            gate.wait(timeout=5)
            return embedder

        app = self._create_app(settings=self._settings(), model_loader=slow_loader)
        with TestClient(app) as client:
            live = client.get("/api/v1/health/live")
            self.assertEqual(live.status_code, 200)
            self.assertEqual(live.json(), {"status": "live"})

            ready_before = client.get("/api/v1/health/ready")
            self.assertEqual(ready_before.status_code, 503)
            self.assertEqual(ready_before.json()["status"], "not_ready")
            self.assertFalse(ready_before.json()["model_loaded"])

            cid, headers = self._create_collection(client)
            blocked_search = client.post(
                f"/api/v1/collections/{cid}/search",
                headers=headers,
                json={"query": "heuristic", "k": 3},
            )
            self.assertEqual(blocked_search.status_code, 503)
            self.assertEqual(blocked_search.json()["code"], "MODEL_NOT_READY")

            gate.set()
            for _ in range(50):
                ready_after = client.get("/api/v1/health/ready")
                if ready_after.status_code == 200:
                    break
                time.sleep(0.02)
            self.assertEqual(ready_after.status_code, 200)
            self.assertEqual(ready_after.json()["status"], "ready")
            self.assertTrue(ready_after.json()["model_loaded"])

    def test_health_readiness_reports_model_load_failure(self):
        def broken_loader(_settings: Settings):
            raise OSError("network offline")

        app = self._create_app(settings=self._settings(), model_loader=broken_loader)
        with TestClient(app) as client:
            for _ in range(50):
                ready = client.get("/api/v1/health/ready")
                if "failed" in (ready.json().get("detail") or "").lower():
                    break
                time.sleep(0.02)
            self.assertEqual(client.get("/api/v1/health/live").status_code, 200)
            self.assertEqual(ready.status_code, 503)
            self.assertIn("failed", ready.json()["detail"].lower())

    def test_collection_lifecycle_auth_and_isolation(self):
        client, _ = self._new_client()
        c1, h1 = self._create_collection(client)
        c2, h2 = self._create_collection(client)

        # Missing token, blank token, wrong token, and query-param token must return 401.
        for bad_headers in ({}, {"X-Collection-Token": "   "}, h2):
            resp = client.get(f"/api/v1/collections/{c1}", headers=bad_headers)
            self.assertEqual(resp.status_code, 401)
            body = resp.json()
            self.assertEqual(body["code"], "INVALID_COLLECTION_TOKEN")
            self.assertNotIn(h2["X-Collection-Token"], resp.text)

        query_token = client.get(f"/api/v1/collections/{c1}?token={h1['X-Collection-Token']}")
        self.assertEqual(query_token.status_code, 401)

        # Non-existent collection returns 404.
        missing = client.get("/api/v1/collections/nonexistent-id", headers=h1)
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["code"], "COLLECTION_NOT_FOUND")

        summary = client.get(f"/api/v1/collections/{c1}", headers=h1)
        self.assertEqual(summary.status_code, 200)
        self.assertEqual(summary.json()["document_count"], 0)

        # Cross-collection isolation on upload/search/delete.
        pdf = _make_pdf(["A heuristic is a rule of thumb."])
        client.post(
            f"/api/v1/collections/{c1}/documents",
            headers=h1,
            files=[("files", ("notes.pdf", pdf, "application/pdf"))],
        )
        c2_docs = client.get(f"/api/v1/collections/{c2}/documents", headers=h2)
        self.assertEqual(c2_docs.status_code, 200)
        self.assertEqual(c2_docs.json()["documents"], [])

        cross_search = client.post(
            f"/api/v1/collections/{c1}/search",
            headers=h2,
            json={"query": "heuristic", "k": 3},
        )
        self.assertEqual(cross_search.status_code, 401)

        deleted = client.delete(f"/api/v1/collections/{c1}", headers=h1)
        self.assertEqual(deleted.status_code, 204)
        self.assertEqual(client.get(f"/api/v1/collections/{c1}", headers=h1).status_code, 404)

    def test_upload_dedup_validation_limits_and_listing(self):
        client, _ = self._new_client(MAX_UPLOAD_MB=1, MAX_PDF_PAGES=2)
        cid, headers = self._create_collection(client)

        pdf_a = _make_pdf(["A heuristic is a rule of thumb for solving a problem."])
        pdf_long = _make_pdf(["Page 1.", "Page 2.", "Page 3."])

        resp = client.post(
            f"/api/v1/collections/{cid}/documents",
            headers=headers,
            files=[
                ("files", ("notes.pdf", pdf_a, "application/pdf")),
                ("files", ("notes.pdf", pdf_a, "application/pdf")),
                ("files", ("bad.txt", b"not a pdf", "text/plain")),
                ("files", ("long.pdf", pdf_long, "application/pdf")),
            ],
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(len(body["added_documents"]), 1)
        self.assertEqual(body["skipped_duplicates"], ["notes.pdf"])
        self.assertEqual(len(body["errors"]), 2)
        self.assertEqual(body["total_documents"], 1)

        listing = client.get(f"/api/v1/collections/{cid}/documents", headers=headers)
        self.assertEqual(listing.status_code, 200)
        docs = listing.json()["documents"]
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["file_name"], "notes.pdf")
        self.assertNotIn("path", docs[0])

        # Oversized upload (> 1 MB) returns 413 during streaming read.
        oversized = b"%PDF-1.4\n" + (b"x" * (1024 * 1024 + 64))
        too_large = client.post(
            f"/api/v1/collections/{cid}/documents",
            headers=headers,
            files=[("files", ("huge.pdf", oversized, "application/pdf"))],
        )
        self.assertEqual(too_large.status_code, 413)
        self.assertEqual(too_large.json()["code"], "UPLOAD_TOO_LARGE")

    def test_download_preview_delete_and_missing_resources(self):
        client, _ = self._new_client()
        cid, headers = self._create_collection(client)
        pdf = _make_pdf(["A heuristic is a rule of thumb for solving a problem."])

        upload = client.post(
            f"/api/v1/collections/{cid}/documents",
            headers=headers,
            files=[("files", ("notes.pdf", pdf, "application/pdf"))],
        )
        doc_id = upload.json()["added_documents"][0]["document_id"]

        dl = client.get(f"/api/v1/collections/{cid}/documents/{doc_id}/download", headers=headers)
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.headers["content-type"], "application/pdf")
        self.assertIn('filename="notes.pdf"', dl.headers["content-disposition"])
        self.assertEqual(dl.content, pdf)

        preview_hit = client.get(
            f"/api/v1/collections/{cid}/documents/{doc_id}/preview/1",
            params={"excerpt": "rule of thumb", "dark": "true"},
            headers=headers,
        )
        self.assertEqual(preview_hit.status_code, 200)
        self.assertEqual(preview_hit.headers["content-type"], "image/png")
        self.assertEqual(preview_hit.headers["x-excerpt-matched"], "true")
        self.assertTrue(preview_hit.content.startswith(b"\x89PNG\r\n\x1a\n"))

        preview_miss = client.get(
            f"/api/v1/collections/{cid}/documents/{doc_id}/preview/1",
            params={"excerpt": "absent phrase"},
            headers=headers,
        )
        self.assertEqual(preview_miss.status_code, 200)
        self.assertEqual(preview_miss.headers["x-excerpt-matched"], "false")

        for bad_page in (0, 5):
            bad_prev = client.get(
                f"/api/v1/collections/{cid}/documents/{doc_id}/preview/{bad_page}",
                headers=headers,
            )
            self.assertEqual(bad_prev.status_code, 404)
            self.assertEqual(bad_prev.json()["code"], "PAGE_NOT_FOUND")

        missing_doc = client.get(f"/api/v1/collections/{cid}/documents/missing-doc/download", headers=headers)
        self.assertEqual(missing_doc.status_code, 404)
        self.assertEqual(missing_doc.json()["code"], "DOCUMENT_NOT_FOUND")

        deleted = client.delete(f"/api/v1/collections/{cid}/documents/{doc_id}", headers=headers)
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json()["total_documents"], 0)
        self.assertEqual(
            client.delete(f"/api/v1/collections/{cid}/documents/{doc_id}", headers=headers).status_code,
            404,
        )

    def test_search_evaluate_validation_and_index_failure_recovery(self):
        client, embedder = self._new_client()
        cid, headers = self._create_collection(client)

        empty_search = client.post(
            f"/api/v1/collections/{cid}/search",
            headers=headers,
            json={"query": "what is heuristic", "k": 3},
        )
        self.assertEqual(empty_search.status_code, 400)
        self.assertEqual(empty_search.json()["code"], "EMPTY_COLLECTION")

        pdf1 = _make_pdf([
            "The Dehazing Mamba Block (DMB) removes haze.\nRefund Window: 30 days",
        ])
        pdf2 = _make_pdf(["Entropy is a measure of uncertainty."])
        client.post(
            f"/api/v1/collections/{cid}/documents",
            headers=headers,
            files=[("files", ("paper.pdf", pdf1, "application/pdf"))],
        )

        # Simulate index build failure on second upload; existing collection stays searchable.
        embedder.fail_on_encode = True
        failed_upload = client.post(
            f"/api/v1/collections/{cid}/documents",
            headers=headers,
            files=[("files", ("entropy.pdf", pdf2, "application/pdf"))],
        )
        self.assertEqual(failed_upload.status_code, 500)
        err_body = failed_upload.json()
        self.assertEqual(err_body["code"], "INDEX_BUILD_FAILED")
        self.assertNotIn("weights.bin", err_body["detail"])
        self.assertNotIn("Traceback", failed_upload.text)

        embedder.fail_on_encode = False
        default_search = client.post(
            f"/api/v1/collections/{cid}/search",
            headers=headers,
            json={"query": "What is DMB and refund window?", "k": 3},
        )
        self.assertEqual(default_search.status_code, 200)
        self.assertEqual(set(default_search.json()["results"].keys()), {"hybrid"})

        search = client.post(
            f"/api/v1/collections/{cid}/search",
            headers=headers,
            json={
                "query": "What is DMB and refund window?",
                "k": 3,
                "methods": ["hybrid", "semantic", "bm25", "tfidf"],
            },
        )
        self.assertEqual(search.status_code, 200)
        search_body = search.json()
        self.assertEqual(set(search_body["results"].keys()), {"hybrid", "semantic", "bm25", "tfidf"})
        for mode in ("hybrid", "semantic", "bm25", "tfidf"):
            hit = search_body["results"][mode][0]
            self.assertEqual(hit["file_name"], "paper.pdf")
            self.assertEqual(hit["page_number"], 1)
            self.assertTrue(hit["excerpt"])
            self.assertTrue(any(f["label"] == "DMB" for f in hit["fields"]))

        for bad_k in (0, -2, 51):
            bad_req = client.post(
                f"/api/v1/collections/{cid}/search",
                headers=headers,
                json={"query": "DMB", "k": bad_k},
            )
            self.assertEqual(bad_req.status_code, 422)
            self.assertEqual(bad_req.json()["code"], "VALIDATION_ERROR")

        eval_resp = client.post(
            f"/api/v1/collections/{cid}/evaluate",
            headers=headers,
            json={
                "k": 3,
                "examples": [
                    {"query": "What is DMB?", "relevant": [{"file": "paper.pdf", "page": 1}]}
                ],
            },
        )
        self.assertEqual(eval_resp.status_code, 200)
        metrics = eval_resp.json()["metrics"]
        self.assertEqual(set(metrics.keys()), {"hybrid", "semantic", "bm25", "tfidf"})
        for mode in ("hybrid", "semantic", "bm25", "tfidf"):
            self.assertEqual(metrics[mode]["recall_at_k"], 1.0)
            self.assertEqual(metrics[mode]["mrr"], 1.0)
            self.assertEqual(metrics[mode]["ndcg_at_k"], 1.0)

        bad_eval = client.post(
            f"/api/v1/collections/{cid}/evaluate",
            headers=headers,
            json={
                "k": 3,
                "examples": [{"query": "DMB", "relevant": [{"file": "paper.pdf", "page": 0}]}],
            },
        )
        self.assertEqual(bad_eval.status_code, 422)
        self.assertEqual(bad_eval.json()["code"], "VALIDATION_ERROR")

    def test_document_access_succeeds_without_model_ready(self):
        import hashlib
        from backend.store.memory import DocumentRecord
        from core.ingest import extract_passages

        gate = threading.Event()
        embedder = _FakeApiEmbedder()

        def slow_loader(_settings: Settings):
            gate.wait(timeout=5)
            return embedder

        app = self._create_app(settings=self._settings(), model_loader=slow_loader)
        pdf = _make_pdf(["A heuristic is a rule of thumb for solving a problem."])
        passages = tuple(extract_passages(pdf, "notes.pdf"))

        try:
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/v1/health/ready").status_code, 503)

                cid, headers = self._create_collection(client)
                state = app.state.store.get_collection(cid, headers["X-Collection-Token"])
                doc_id = "doc-preseeded-1"
                with state.lock:
                    state.documents[doc_id] = DocumentRecord(
                        document_id=doc_id,
                        file_name="notes.pdf",
                        original_name="notes.pdf",
                        sha256=hashlib.sha256(pdf).hexdigest(),
                        page_count=1,
                        size_bytes=len(pdf),
                        raw_bytes=pdf,
                        passages=passages,
                        created_at=time.time(),
                    )
                    state.passages = list(passages)
                    state.total_bytes = len(pdf)

                # Listing, download, and preview must work while model is not ready.
                listing = client.get(f"/api/v1/collections/{cid}/documents", headers=headers)
                self.assertEqual(listing.status_code, 200)
                self.assertEqual(listing.json()["documents"][0]["document_id"], doc_id)

                dl = client.get(f"/api/v1/collections/{cid}/documents/{doc_id}/download", headers=headers)
                self.assertEqual(dl.status_code, 200)
                self.assertEqual(dl.content, pdf)

                preview = client.get(
                    f"/api/v1/collections/{cid}/documents/{doc_id}/preview/1",
                    params={"excerpt": "rule of thumb"},
                    headers=headers,
                )
                self.assertEqual(preview.status_code, 200)
                self.assertEqual(preview.headers["x-excerpt-matched"], "true")
                self.assertTrue(preview.content.startswith(b"\x89PNG\r\n\x1a\n"))

                # Auth (401) and missing resource checks (404) still hold without model readiness.
                self.assertEqual(
                    client.get(
                        f"/api/v1/collections/{cid}/documents/{doc_id}/download",
                        headers={"X-Collection-Token": "wrong"},
                    ).status_code,
                    401,
                )
                self.assertEqual(
                    client.get(
                        f"/api/v1/collections/{cid}/documents/{doc_id}/preview/1",
                    ).status_code,
                    401,
                )
                self.assertEqual(
                    client.get(
                        f"/api/v1/collections/{cid}/documents/missing/download",
                        headers=headers,
                    ).status_code,
                    404,
                )
                for bad_page in (0, 9):
                    self.assertEqual(
                        client.get(
                            f"/api/v1/collections/{cid}/documents/{doc_id}/preview/{bad_page}",
                            headers=headers,
                        ).status_code,
                        404,
                    )

                # Embedding-dependent operations still require the model (503).
                search_resp = client.post(
                    f"/api/v1/collections/{cid}/search",
                    headers=headers,
                    json={"query": "heuristic", "k": 3},
                )
                self.assertEqual(search_resp.status_code, 503)
                self.assertEqual(search_resp.json()["code"], "MODEL_NOT_READY")

                upload_resp = client.post(
                    f"/api/v1/collections/{cid}/documents",
                    headers=headers,
                    files=[("files", ("new.pdf", pdf, "application/pdf"))],
                )
                self.assertEqual(upload_resp.status_code, 503)
                self.assertEqual(upload_resp.json()["code"], "MODEL_NOT_READY")

                delete_resp = client.delete(
                    f"/api/v1/collections/{cid}/documents/{doc_id}",
                    headers=headers,
                )
                self.assertEqual(delete_resp.status_code, 503)
                self.assertEqual(delete_resp.json()["code"], "MODEL_NOT_READY")
        finally:
            gate.set()


if __name__ == "__main__":
    unittest.main()
