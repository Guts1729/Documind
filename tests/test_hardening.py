"""Phase 4 production hardening, security, resource limits, and observability tests."""
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
import re
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pymupdf
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from backend.services.ingestion import _sanitize_filename
from frontend.api_client import ApiClientError, BackendTimeoutError, DocuMindApiClient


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


class _FakeHardeningEmbedder:
    def _encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lowered = text.casefold()
            vec = np.array(
                [
                    float(len(re.findall(r"heuristic", lowered))),
                    float(len(re.findall(r"entropy", lowered))),
                    1.0,
                ],
                dtype=np.float32,
            )
            rows.append(vec / float(np.linalg.norm(vec)))
        return np.vstack(rows)

    def encode_document(self, texts: list[str], **_kwargs) -> np.ndarray:
        return self._encode(texts)

    def encode_query(self, texts: list[str], **_kwargs) -> np.ndarray:
        return self._encode(texts)


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


class ProductionHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self._app_idx = 0

    def _settings(self, **overrides) -> Settings:
        if "DOCUMIND_DATA_DIR" not in overrides:
            self._app_idx += 1
            overrides["DOCUMIND_DATA_DIR"] = Path(self._tmpdir.name) / f"hardening_{self._app_idx}"
        return Settings(_env_file=None, **overrides)

    def _create_app(self, **kwargs):
        app = create_app(**kwargs)
        self.addCleanup(app.state.store.close)
        return app

    def test_correlation_ids_sanitized_and_attached_to_responses_and_errors(self):
        app = self._create_app(settings=self._settings(), model=_FakeHardeningEmbedder())
        client = TestClient(app)

        ok_resp = client.get("/api/v1/health/live", headers={"X-Request-ID": "trace-abc_123"})
        self.assertEqual(ok_resp.status_code, 200)
        self.assertEqual(ok_resp.headers["x-request-id"], "trace-abc_123")

        # Unsafe/control-char request IDs must be replaced rather than echoed.
        bad_id_resp = client.get(
            "/api/v1/collections/missing",
            headers={"X-Request-ID": "bad\r\nid injected", "X-Collection-Token": "tok"},
        )
        self.assertEqual(bad_id_resp.status_code, 404)
        body = bad_id_resp.json()
        self.assertTrue(body["request_id"])
        self.assertNotIn("injected", body["request_id"])
        self.assertEqual(bad_id_resp.headers["x-request-id"], body["request_id"])

        # Explicit valid request ID propagates into error JSON and headers.
        err_resp = client.post(
            "/api/v1/collections/missing/search",
            headers={"X-Request-ID": "req-401-check"},
            json={"query": "test", "k": 3},
        )
        self.assertEqual(err_resp.status_code, 401)
        self.assertEqual(err_resp.json()["request_id"], "req-401-check")
        self.assertEqual(err_resp.headers["x-request-id"], "req-401-check")

    def test_unexpected_internal_errors_never_leak_stack_traces_or_paths(self):
        app = self._create_app(settings=self._settings(), model=_FakeHardeningEmbedder())

        @app.get("/api/v1/_boom_test")
        def _boom():
            raise RuntimeError("secret C:\\internal\\db.sqlite failure")

        client = TestClient(app, raise_server_exceptions=False)
        resp = client.get("/api/v1/_boom_test", headers={"X-Request-ID": "boom-1"})
        self.assertEqual(resp.status_code, 500)
        body = resp.json()
        self.assertEqual(body["code"], "INTERNAL_SERVER_ERROR")
        self.assertEqual(body["request_id"], "boom-1")
        self.assertNotIn("db.sqlite", resp.text)
        self.assertNotIn("Traceback", resp.text)

    def test_logs_include_request_id_and_never_leak_tokens_queries_or_document_text(self):
        documind_logger = logging.getLogger("documind")
        handler = _ListLogHandler()
        handler.setFormatter(logging.Formatter("[req=%(request_id)s] %(name)s %(message)s"))
        documind_logger.addHandler(handler)
        try:
            app = self._create_app(settings=self._settings(), model=_FakeHardeningEmbedder())
            client = TestClient(app)

            created = client.post("/api/v1/collections", headers={"X-Request-ID": "req-create"})
            cid = created.json()["collection_id"]
            token = created.json()["collection_token"]
            secret_doc_phrase = "CONFIDENTIAL_DOC_SECRET_991"
            secret_query_phrase = "CONFIDENTIAL_QUERY_SECRET_882"
            pdf = _make_pdf([f"A heuristic is a rule of thumb. {secret_doc_phrase}."])

            client.post(
                f"/api/v1/collections/{cid}/documents",
                headers={"X-Collection-Token": token, "X-Request-ID": "req-ingest"},
                files=[("files", ("secret.pdf", pdf, "application/pdf"))],
            )
            client.post(
                f"/api/v1/collections/{cid}/search",
                headers={"X-Collection-Token": token, "X-Request-ID": "req-search"},
                json={"query": secret_query_phrase, "k": 3},
            )
            client.get(
                f"/api/v1/collections/{cid}",
                headers={"X-Collection-Token": "wrong-token-value", "X-Request-ID": "req-unauth"},
            )
            client.delete(
                f"/api/v1/collections/{cid}",
                headers={"X-Collection-Token": token, "X-Request-ID": "req-del"},
            )
        finally:
            documind_logger.removeHandler(handler)

        joined = "\n".join(handler.messages)
        self.assertIn("[req=req-ingest]", joined)
        self.assertIn("[req=req-search]", joined)
        self.assertIn("duration_ms=", joined)
        self.assertNotIn(token, joined)
        self.assertNotIn("wrong-token-value", joined)
        self.assertNotIn(secret_doc_phrase, joined)
        self.assertNotIn(secret_query_phrase, joined)

    def test_filename_sanitization_header_injection_and_upload_limits(self):
        self.assertEqual(_sanitize_filename("../../evil\r\n;x=1.pdf"), "evil;x=1.pdf")
        self.assertEqual(_sanitize_filename(".."), "document.pdf")
        self.assertEqual(_sanitize_filename("."), "document.pdf")
        self.assertLessEqual(len(_sanitize_filename("a" * 250 + ".pdf")), 180)

        app = self._create_app(
            settings=self._settings(
                MAX_UPLOAD_FILES=2,
                MAX_DOCUMENTS_PER_COLLECTION=2,
                MAX_JSON_BODY_BYTES=1024,
            ),
            model=_FakeHardeningEmbedder(),
        )
        client = TestClient(app)
        created = client.post("/api/v1/collections").json()
        cid, token = created["collection_id"], created["collection_token"]
        headers = {"X-Collection-Token": token}

        # Oversized JSON body rejected before parsing.
        big_json = client.post(
            f"/api/v1/collections/{cid}/search",
            headers=headers,
            json={"query": "x" * 2048, "k": 3},
        )
        self.assertEqual(big_json.status_code, 413)
        self.assertEqual(big_json.json()["code"], "UPLOAD_TOO_LARGE")

        # Batch file count limit enforced cleanly.
        pdf1 = _make_pdf(["First PDF heuristic content."])
        pdf2 = _make_pdf(["Second PDF entropy content."])
        pdf3 = _make_pdf(["Third PDF additional content."])
        too_many = client.post(
            f"/api/v1/collections/{cid}/documents",
            headers=headers,
            files=[
                ("files", ("a.pdf", pdf1, "application/pdf")),
                ("files", ("b.pdf", pdf2, "application/pdf")),
                ("files", ("c.pdf", pdf3, "application/pdf")),
            ],
        )
        self.assertEqual(too_many.status_code, 400)

        # Header injection characters stripped in Content-Disposition; non-ASCII uses RFC 5987.
        tricky_name = 'report";evil=1\r\n—v2.pdf'
        up = client.post(
            f"/api/v1/collections/{cid}/documents",
            headers=headers,
            files=[("files", (tricky_name, pdf1, "application/pdf")), ("files", ("b.pdf", pdf2, "application/pdf"))],
        )
        self.assertEqual(up.status_code, 200)
        self.assertEqual(up.json()["total_documents"], 2)
        doc1_id = up.json()["added_documents"][0]["document_id"]
        dl = client.get(f"/api/v1/collections/{cid}/documents/{doc1_id}/download", headers=headers)
        self.assertEqual(dl.status_code, 200)
        disp = dl.headers["content-disposition"]
        self.assertNotIn("\r", disp)
        self.assertNotIn("\n", disp)
        self.assertIn("filename*=UTF-8''", disp)

        # Per-collection document cap enforced without corrupting existing documents.
        capped = client.post(
            f"/api/v1/collections/{cid}/documents",
            headers=headers,
            files=[("files", ("c.pdf", pdf3, "application/pdf"))],
        )
        self.assertEqual(capped.status_code, 200)
        self.assertEqual(capped.json()["added_documents"], [])
        self.assertIn("document limit (2)", capped.json()["errors"][0]["detail"])
        self.assertEqual(capped.json()["total_documents"], 2)

    def test_model_manager_failure_visibility_and_retry_recovery(self):
        attempts = {"count": 0}
        embedder = _FakeHardeningEmbedder()

        def flaky_loader(_settings: Settings):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise OSError("temporary network outage")
            return embedder

        app = self._create_app(settings=self._settings(), model_loader=flaky_loader)
        with TestClient(app) as client:
            for _ in range(50):
                ready1 = client.get("/api/v1/health/ready")
                if "failed" in (ready1.json().get("detail") or "").lower():
                    break
                time.sleep(0.02)
            self.assertEqual(client.get("/api/v1/health/live").status_code, 200)
            self.assertEqual(ready1.status_code, 503)

            # Safe recovery path via ModelManager.retry_loading()
            self.assertTrue(app.state.model_manager.retry_loading())
            for _ in range(50):
                ready2 = client.get("/api/v1/health/ready")
                if ready2.status_code == 200:
                    break
                time.sleep(0.02)
            self.assertEqual(ready2.status_code, 200)
            self.assertTrue(ready2.json()["model_loaded"])

    def test_concurrent_api_operations_keep_indexes_consistent(self):
        app = self._create_app(settings=self._settings(), model=_FakeHardeningEmbedder())
        with TestClient(app) as client:
            created = client.post("/api/v1/collections").json()
            cid, token = created["collection_id"], created["collection_token"]
            headers = {"X-Collection-Token": token}
            seed_pdf = _make_pdf(["A heuristic guides search."])
            client.post(
                f"/api/v1/collections/{cid}/documents",
                headers=headers,
                files=[("files", ("seed.pdf", seed_pdf, "application/pdf"))],
            )

            def upload_worker(idx: int):
                pdf = _make_pdf([f"Entropy study document {idx} with heuristic details {idx}."])
                resp = client.post(
                    f"/api/v1/collections/{cid}/documents",
                    headers=headers,
                    files=[("files", ("concurrent.pdf", pdf, "application/pdf"))],
                )
                return resp.status_code

            def search_worker(_idx: int):
                resp = client.post(
                    f"/api/v1/collections/{cid}/search",
                    headers=headers,
                    json={"query": "heuristic", "k": 3, "methods": ["hybrid", "bm25"]},
                )
                return resp.status_code

            with ThreadPoolExecutor(max_workers=6) as pool:
                up_futs = [pool.submit(upload_worker, i) for i in range(5)]
                sc_futs = [pool.submit(search_worker, i) for i in range(10)]
                for fut in up_futs:
                    self.assertEqual(fut.result(), 200)
                for fut in sc_futs:
                    self.assertEqual(fut.result(), 200)

            state = app.state.store.get_collection(cid, token)
            with state.lock:
                self.assertEqual(state.document_count, 6)
                self.assertEqual(len(state.passages), 6)
                self.assertEqual(len(state.semantic_index.passages), 6)
                self.assertEqual(len(state.bm25_index.passages), 6)

    def test_frontend_client_request_id_and_model_not_ready_handling(self):
        def timeout_handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectTimeout("connect timeout")

        timeout_client = DocuMindApiClient(
            "http://testserver",
            client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
        )
        with self.assertRaises(BackendTimeoutError):
            timeout_client.check_readiness()

        def not_ready_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/health/ready"):
                return httpx.Response(
                    503,
                    headers={"X-Request-ID": "req-nr-1"},
                    json={
                        "status": "not_ready",
                        "model_name": "all-MiniLM-L6-v2",
                        "model_loaded": False,
                        "detail": "Embedding model is loading",
                    },
                )
            return httpx.Response(
                503,
                headers={"X-Request-ID": "req-nr-2"},
                json={
                    "detail": "Embedding model is still loading; try again shortly.",
                    "code": "MODEL_NOT_READY",
                    "request_id": "req-nr-2",
                },
            )

        nr_client = DocuMindApiClient(
            "http://testserver",
            client=httpx.Client(transport=httpx.MockTransport(not_ready_handler)),
        )
        with self.assertRaises(ApiClientError) as ctx:
            nr_client.search("cid", "tok", "heuristic")
        self.assertEqual(ctx.exception.code, "MODEL_NOT_READY")
        self.assertEqual(ctx.exception.request_id, "req-nr-2")

        with patch("frontend.app.build_api_client", return_value=nr_client):
            at = AppTest.from_file(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "app.py")).run(timeout=15)
            self.assertFalse(at.exception)
            self.assertTrue(any("still loading" in cap.value.lower() for cap in at.caption))

    def test_json_body_limits_with_content_length_and_chunked_streaming(self):
        app = self._create_app(
            settings=self._settings(MAX_JSON_BODY_BYTES=1024),
            model=_FakeHardeningEmbedder(),
        )
        client = TestClient(app)
        created = client.post("/api/v1/collections").json()
        cid, token = created["collection_id"], created["collection_token"]
        headers = {"X-Collection-Token": token, "Content-Type": "application/json"}
        pdf = _make_pdf(["A heuristic is a rule of thumb for search."])
        client.post(
            f"/api/v1/collections/{cid}/documents",
            headers={"X-Collection-Token": token},
            files=[("files", ("notes.pdf", pdf, "application/pdf"))],
        )

        # 1. Valid JSON with Content-Length below limit succeeds.
        ok_resp = client.post(
            f"/api/v1/collections/{cid}/search",
            headers=headers,
            json={"query": "heuristic", "k": 3},
        )
        self.assertEqual(ok_resp.status_code, 200)

        # 2. JSON exceeding limit with explicit Content-Length returns 413.
        oversized_cl = client.post(
            f"/api/v1/collections/{cid}/search",
            headers=headers,
            json={"query": "x" * 2048, "k": 3},
        )
        self.assertEqual(oversized_cl.status_code, 413)
        self.assertEqual(oversized_cl.json()["code"], "UPLOAD_TOO_LARGE")

        # 3. Normal chunked JSON (no Content-Length) within limit succeeds.
        def small_chunks():
            yield b'{"query": "'
            yield b"heuristic"
            yield b'", "k": 3}'

        chunked_ok = client.post(
            f"/api/v1/collections/{cid}/search",
            headers=headers,
            content=small_chunks(),
        )
        self.assertNotIn("content-length", chunked_ok.request.headers)
        self.assertEqual(chunked_ok.status_code, 200)
        self.assertEqual(chunked_ok.json()["results"]["hybrid"][0]["file_name"], "notes.pdf")

        # 4. Chunked JSON (no Content-Length) exceeding limit returns 413.
        def huge_chunks():
            yield b'{"query": "'
            for _ in range(100):
                yield b"a" * 256
            yield b'", "k": 3}'

        chunked_too_big = client.post(
            f"/api/v1/collections/{cid}/search",
            headers=headers,
            content=huge_chunks(),
        )
        self.assertNotIn("content-length", chunked_too_big.request.headers)
        self.assertEqual(chunked_too_big.status_code, 413)
        self.assertEqual(chunked_too_big.json()["code"], "UPLOAD_TOO_LARGE")

        # 5. Direct ASGI streaming verification: bounded_receive halts pulling chunks once limit is exceeded.
        import asyncio
        import json as _json

        pulled_chunks = {"count": 0}
        sent_messages: list[dict] = []

        async def run_asgi_stream():
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": f"/api/v1/collections/{cid}/search",
                "raw_path": f"/api/v1/collections/{cid}/search".encode("ascii"),
                "query_string": b"",
                "headers": [
                    (b"host", b"testserver"),
                    (b"content-type", b"application/json"),
                    (b"x-collection-token", token.encode("ascii")),
                    (b"transfer-encoding", b"chunked"),
                ],
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            }

            async def asgi_receive():
                pulled_chunks["count"] += 1
                if pulled_chunks["count"] <= 100:
                    return {"type": "http.request", "body": b"a" * 256, "more_body": pulled_chunks["count"] < 100}
                return {"type": "http.disconnect"}

            async def asgi_send(msg):
                sent_messages.append(msg)

            await app(scope, asgi_receive, asgi_send)

        asyncio.run(run_asgi_stream())
        self.assertEqual(sent_messages[0]["status"], 413)
        self.assertEqual(_json.loads(sent_messages[1]["body"])["code"], "UPLOAD_TOO_LARGE")
        self.assertEqual(pulled_chunks["count"], 5)  # 5 * 256 = 1280 > 1024; stopped without pulling 100 chunks

    def test_health_retry_endpoint_recovers_and_prevents_duplicate_loads(self):
        attempts = {"count": 0}
        retry_gate = threading.Event()
        retry_started_event = threading.Event()
        embedder = _FakeHardeningEmbedder()

        def controlled_loader(_settings: Settings):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise OSError("initial network failure")
            retry_started_event.set()
            retry_gate.wait(timeout=5)
            return embedder

        app = self._create_app(settings=self._settings(), model_loader=controlled_loader)
        try:
            with TestClient(app) as client:
                for _ in range(50):
                    ready1 = client.get("/api/v1/health/ready")
                    if "failed" in (ready1.json().get("detail") or "").lower():
                        break
                    time.sleep(0.02)
                self.assertEqual(ready1.status_code, 503)

                # Health probes must never trigger model downloads on their own.
                for _ in range(3):
                    self.assertEqual(client.get("/api/v1/health/live").status_code, 200)
                    self.assertEqual(client.get("/api/v1/health/ready").status_code, 503)
                self.assertEqual(attempts["count"], 1)

                # Explicit operator retry starts exactly one background load.
                r1 = client.post("/api/v1/health/retry")
                self.assertEqual(r1.status_code, 202)
                self.assertTrue(r1.json()["retry_started"])
                self.assertTrue(retry_started_event.wait(timeout=3))

                # Concurrent/repeated retry calls while loading must not start duplicate loads.
                r2 = client.post("/api/v1/health/retry")
                self.assertEqual(r2.status_code, 202)
                self.assertFalse(r2.json()["retry_started"])
                self.assertEqual(attempts["count"], 2)

                retry_gate.set()
                for _ in range(50):
                    ready2 = client.get("/api/v1/health/ready")
                    if ready2.status_code == 200:
                        break
                    time.sleep(0.02)
                self.assertEqual(ready2.status_code, 200)
                self.assertTrue(ready2.json()["model_loaded"])

                r3 = client.post("/api/v1/health/retry")
                self.assertEqual(r3.status_code, 200)
                self.assertFalse(r3.json()["retry_started"])
                self.assertEqual(attempts["count"], 2)
        finally:
            retry_gate.set()


if __name__ == "__main__":
    unittest.main()
