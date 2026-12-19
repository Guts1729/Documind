"""Unit tests for FrontendSettings and DocuMindApiClient using mocked HTTP transport."""
import json
import os
import unittest
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from frontend.api_client import (
    ApiClientError,
    BackendTimeoutError,
    BackendUnavailableError,
    CollectionExpiredOrMissingError,
    DocuMindApiClient,
    MalformedApiResponseError,
    ResourceNotFoundError,
    UnauthorizedCollectionError,
)
from frontend.config import FrontendSettings, get_frontend_settings


def _mock_client(handler) -> DocuMindApiClient:
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    return DocuMindApiClient("http://backend.local:8000", api_prefix="/api/v1", timeout=5.0, client=http_client)


class FrontendConfigTests(unittest.TestCase):
    def setUp(self):
        get_frontend_settings.cache_clear()

    def tearDown(self):
        get_frontend_settings.cache_clear()

    def test_frontend_settings_defaults_and_shared_values(self):
        with patch.dict(os.environ, {}, clear=True):
            cfg = FrontendSettings(_env_file=None)
        self.assertEqual(cfg.BACKEND_URL, "http://localhost:8000")
        self.assertEqual(cfg.REQUEST_TIMEOUT_SECONDS, 60.0)
        self.assertEqual(cfg.API_PREFIX, cfg.shared.API_PREFIX)
        self.assertEqual(cfg.MODEL_NAME, cfg.shared.MODEL_NAME)
        self.assertEqual(cfg.MAX_UPLOAD_MB, cfg.shared.MAX_UPLOAD_MB)
        self.assertEqual(cfg.MAX_PDF_PAGES, cfg.shared.MAX_PDF_PAGES)

    def test_invalid_frontend_settings_rejected(self):
        with self.assertRaises(ValidationError):
            FrontendSettings(_env_file=None, BACKEND_URL="ftp://invalid")
        with self.assertRaises(ValidationError):
            FrontendSettings(_env_file=None, REQUEST_TIMEOUT_SECONDS=0)


class ApiClientTests(unittest.TestCase):
    def test_create_collection_and_health_checks(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v1/health/live":
                return httpx.Response(200, json={"status": "live"})
            if request.url.path == "/api/v1/health/ready":
                return httpx.Response(
                    503,
                    json={
                        "status": "not_ready",
                        "model_name": "all-MiniLM-L6-v2",
                        "model_loaded": False,
                        "detail": "Embedding model is loading",
                    },
                )
            if request.method == "POST" and request.url.path == "/api/v1/collections":
                return httpx.Response(
                    201,
                    json={
                        "collection_id": "col-123",
                        "collection_token": "secret-tok",
                        "created_at": 1700000000.0,
                    },
                )
            raise AssertionError(f"Unexpected request: {request.method} {request.url}")

        client = _mock_client(handler)
        self.assertEqual(client.check_liveness().status, "live")
        ready = client.check_readiness()
        self.assertFalse(ready.model_loaded)
        self.assertEqual(ready.model_name, "all-MiniLM-L6-v2")

        creds = client.create_collection()
        self.assertEqual(creds.collection_id, "col-123")
        self.assertEqual(creds.collection_token, "secret-tok")

    def test_auth_headers_upload_search_evaluate_download_and_preview(self):
        seen_headers: list[tuple[str, str, str | None]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_headers.append((request.method, str(request.url), request.headers.get("x-collection-token")))
            self.assertNotIn("secret-tok", str(request.url))

            if request.url.path == "/api/v1/collections/col-1/documents" and request.method == "POST":
                return httpx.Response(
                    200,
                    json={
                        "collection_id": "col-1",
                        "added_documents": [
                            {
                                "document_id": "doc-1",
                                "file_name": "notes.pdf",
                                "original_name": "notes.pdf",
                                "page_count": 1,
                                "size_bytes": 120,
                                "passage_count": 1,
                                "created_at": 100.0,
                            }
                        ],
                        "skipped_duplicates": [],
                        "errors": [],
                        "total_documents": 1,
                        "total_passages": 1,
                    },
                )
            if request.url.path == "/api/v1/collections/col-1/search":
                payload = json.loads(request.content)
                self.assertEqual(payload["query"], "what is DMB")
                self.assertEqual(payload["k"], 5)
                return httpx.Response(
                    200,
                    json={
                        "collection_id": "col-1",
                        "query": "what is DMB",
                        "k": 5,
                        "results": {
                            "semantic": [
                                {
                                    "passage_id": "notes.pdf:1:1",
                                    "document_id": "doc-1",
                                    "file_name": "notes.pdf",
                                    "page_number": 1,
                                    "text": "The Dehazing Mamba Block (DMB) removes haze.",
                                    "score": 0.91,
                                    "rank": 1,
                                    "method": "semantic",
                                    "excerpt": "The Dehazing Mamba Block (DMB) removes haze.",
                                    "fields": [{"label": "DMB", "value": "Dehazing Mamba Block"}],
                                }
                            ],
                            "tfidf": [],
                        },
                    },
                )
            if request.url.path == "/api/v1/collections/col-1/evaluate":
                return httpx.Response(
                    200,
                    json={
                        "collection_id": "col-1",
                        "k": 5,
                        "query_count": 1,
                        "metrics": {
                            "semantic": {"precision_at_k": 0.2, "recall_at_k": 1.0, "mrr": 1.0},
                            "tfidf": {"precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0},
                        },
                    },
                )
            if request.url.path == "/api/v1/collections/col-1/documents/doc-1/download":
                return httpx.Response(
                    200,
                    content=b"%PDF-1.4\nbody",
                    headers={"Content-Disposition": 'attachment; filename="notes.pdf"'},
                )
            if request.url.path == "/api/v1/collections/col-1/documents/doc-1/preview/1":
                self.assertEqual(request.url.params.get("dark"), "true")
                return httpx.Response(
                    200,
                    content=b"\x89PNG\r\n\x1a\npngdata",
                    headers={"X-Excerpt-Matched": "true"},
                )
            raise AssertionError(f"Unhandled route: {request.method} {request.url}")

        client = _mock_client(handler)
        ingest = client.upload_documents("col-1", "secret-tok", [("notes.pdf", b"%PDF-1.4")])
        self.assertEqual(ingest.added_documents[0].document_id, "doc-1")

        search = client.search("col-1", "secret-tok", "what is DMB", k=5)
        self.assertEqual(search.results["semantic"][0].fields[0].label, "DMB")

        ev = client.evaluate("col-1", "secret-tok", [{"query": "q", "relevant": [{"file": "notes.pdf"}]}], k=5)
        self.assertEqual(ev.metrics["semantic"].mrr, 1.0)

        name, raw = client.download_document("col-1", "secret-tok", "doc-1")
        self.assertEqual(name, "notes.pdf")
        self.assertEqual(raw, b"%PDF-1.4\nbody")

        preview = client.get_page_preview("col-1", "secret-tok", "doc-1", 1, excerpt="DMB", dark=True)
        self.assertTrue(preview.excerpt_matched)
        self.assertTrue(preview.image_bytes.startswith(b"\x89PNG"))

        self.assertTrue(all(token == "secret-tok" for _, _, token in seen_headers))

    def test_network_timeout_auth_expiry_and_malformed_errors(self):
        def unavailable(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        with self.assertRaises(BackendUnavailableError):
            _mock_client(unavailable).check_liveness()

        def timed_out(_request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out")

        with self.assertRaises(BackendTimeoutError):
            _mock_client(timed_out).search("c1", "t1", "q")

        def invalid_token(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                json={"detail": "Invalid or missing collection token", "code": "INVALID_COLLECTION_TOKEN"},
            )

        with self.assertRaises(UnauthorizedCollectionError) as ctx:
            _mock_client(invalid_token).get_collection("c1", "my-secret-token")
        self.assertNotIn("my-secret-token", str(ctx.exception))

        def expired_collection(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                404,
                json={"detail": "Collection not found", "code": "COLLECTION_NOT_FOUND"},
            )

        with self.assertRaises(CollectionExpiredOrMissingError):
            _mock_client(expired_collection).get_collection("c1", "tok")

        def missing_doc(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                404,
                json={"detail": "Document not found", "code": "DOCUMENT_NOT_FOUND"},
            )

        with self.assertRaises(ResourceNotFoundError):
            _mock_client(missing_doc).download_document("c1", "tok", "d1")

        def bad_json(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"<html>oops</html>")

        with self.assertRaises(MalformedApiResponseError):
            _mock_client(bad_json).create_collection()

        def missing_fields(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"unexpected": True})

        with self.assertRaises(MalformedApiResponseError):
            _mock_client(missing_fields).create_collection()

        def server_error(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"detail": "Traceback /internal/path", "code": "INTERNAL_SERVER_ERROR"})

        with self.assertRaises(ApiClientError) as err_ctx:
            _mock_client(server_error).create_collection()
        self.assertNotIn("/internal/path", str(err_ctx.exception))


if __name__ == "__main__":
    unittest.main()
