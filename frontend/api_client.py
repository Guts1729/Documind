"""HTTP client for communicating with the DocuMind FastAPI backend."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import re
from typing import Any

import httpx


class ApiClientError(RuntimeError):
    """Base user-safe error raised when calling the DocuMind backend API."""

    def __init__(
        self,
        detail: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        self.code = code
        self.request_id = request_id


class BackendUnavailableError(ApiClientError):
    """Raised when the backend service cannot be reached."""


class BackendTimeoutError(ApiClientError):
    """Raised when a backend API request times out."""


class UnauthorizedCollectionError(ApiClientError):
    """Raised when the collection token is missing or rejected (HTTP 401)."""


class CollectionExpiredOrMissingError(ApiClientError):
    """Raised when the collection does not exist or has expired (HTTP 404)."""


class ResourceNotFoundError(ApiClientError):
    """Raised when a requested document or page is not found (HTTP 404)."""


class MalformedApiResponseError(ApiClientError):
    """Raised when the backend returns unexpected or invalid JSON."""


@dataclass(frozen=True)
class HealthStatus:
    status: str
    model_name: str | None = None
    model_loaded: bool = False
    detail: str | None = None


@dataclass(frozen=True)
class CollectionCredentials:
    collection_id: str
    collection_token: str
    created_at: float


@dataclass(frozen=True)
class DocumentSummary:
    document_id: str
    file_name: str
    original_name: str
    page_count: int
    size_bytes: int
    passage_count: int
    created_at: float


@dataclass(frozen=True)
class CollectionInfo:
    collection_id: str
    document_count: int
    passage_count: int
    total_bytes: int
    documents: list[DocumentSummary]


@dataclass(frozen=True)
class IngestErrorInfo:
    file_name: str
    detail: str


@dataclass(frozen=True)
class IngestResult:
    collection_id: str
    added_documents: list[DocumentSummary]
    skipped_duplicates: list[str]
    errors: list[IngestErrorInfo]
    total_documents: int
    total_passages: int


@dataclass(frozen=True)
class RelevantField:
    label: str
    value: str


@dataclass(frozen=True)
class SearchHit:
    passage_id: str
    document_id: str
    file_name: str
    page_number: int
    text: str
    score: float
    rank: int
    method: str
    excerpt: str
    fields: list[RelevantField]


@dataclass(frozen=True)
class SearchResponseData:
    collection_id: str
    query: str
    k: int
    results: dict[str, list[SearchHit]]


@dataclass(frozen=True)
class EvaluationMetrics:
    precision_at_k: float | None
    recall_at_k: float | None
    mrr: float | None
    ndcg_at_k: float | None = None
    map_at_k: float | None = None
    hit_rate_at_k: float | None = None
    mean_latency_ms: float | None = None
    p50_latency_ms: float | None = None
    p95_latency_ms: float | None = None


@dataclass(frozen=True)
class EvaluateResponseData:
    collection_id: str
    k: int
    query_count: int
    metrics: dict[str, EvaluationMetrics]


@dataclass(frozen=True)
class PagePreview:
    image_bytes: bytes
    excerpt_matched: bool


def _parse_document(raw: Any) -> DocumentSummary:
    if not isinstance(raw, dict):
        raise MalformedApiResponseError("Invalid document metadata from backend.")
    try:
        return DocumentSummary(
            document_id=str(raw["document_id"]),
            file_name=str(raw["file_name"]),
            original_name=str(raw["original_name"]),
            page_count=int(raw["page_count"]),
            size_bytes=int(raw["size_bytes"]),
            passage_count=int(raw["passage_count"]),
            created_at=float(raw["created_at"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise MalformedApiResponseError("Invalid document metadata from backend.") from exc


def _parse_hit(raw: Any) -> SearchHit:
    if not isinstance(raw, dict):
        raise MalformedApiResponseError("Invalid search hit from backend.")
    try:
        raw_fields = raw.get("fields", [])
        if not isinstance(raw_fields, list):
            raise TypeError("fields must be a list")
        fields = [
            RelevantField(label=str(item["label"]), value=str(item["value"]))
            for item in raw_fields
        ]
        return SearchHit(
            passage_id=str(raw["passage_id"]),
            document_id=str(raw["document_id"]),
            file_name=str(raw["file_name"]),
            page_number=int(raw["page_number"]),
            text=str(raw["text"]),
            score=float(raw["score"]),
            rank=int(raw["rank"]),
            method=str(raw["method"]),
            excerpt=str(raw["excerpt"]),
            fields=fields,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise MalformedApiResponseError("Invalid search hit from backend.") from exc


def _filename_from_disposition(header_value: str | None) -> str:
    if not header_value:
        return "document.pdf"
    match = re.search(r'filename="([^"]+)"', header_value)
    if match:
        return match.group(1)
    return "document.pdf"


class DocuMindApiClient:
    """Thin synchronous HTTP client wrapping DocuMind FastAPI v1 endpoints."""

    def __init__(
        self,
        base_url: str,
        *,
        api_prefix: str = "/api/v1",
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        cleaned_prefix = api_prefix.strip()
        if cleaned_prefix and not cleaned_prefix.startswith("/"):
            cleaned_prefix = "/" + cleaned_prefix
        self._base_url = base_url.strip().rstrip("/")
        self._api_prefix = cleaned_prefix.rstrip("/")
        self._timeout = httpx.Timeout(timeout, connect=min(timeout, 10.0))
        self._external_client = client

    def _url(self, path: str) -> str:
        suffix = path if path.startswith("/") else f"/{path}"
        return f"{self._base_url}{self._api_prefix}{suffix}"

    @staticmethod
    def _auth_headers(token: str) -> dict[str, str]:
        return {"X-Collection-Token": token}

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        url = self._url(path)
        try:
            if self._external_client is not None:
                return self._external_client.request(method, url, **kwargs)
            with httpx.Client(timeout=self._timeout) as client:
                return client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            raise BackendTimeoutError("The DocuMind backend timed out. Please try again.") from exc
        except httpx.RequestError as exc:
            raise BackendUnavailableError("Could not reach the DocuMind backend service.") from exc

    @staticmethod
    def _parse_json(response: httpx.Response) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError as exc:
            raise MalformedApiResponseError(
                "Received an invalid response from the backend.",
                status_code=response.status_code,
            ) from exc
        if not isinstance(data, dict):
            raise MalformedApiResponseError(
                "Received an unexpected response format from the backend.",
                status_code=response.status_code,
            )
        return data

    def _raise_for_error(self, response: httpx.Response) -> None:
        if 200 <= response.status_code < 300:
            return
        code: str | None = None
        request_id: str | None = response.headers.get("x-request-id")
        detail = f"Backend request failed (HTTP {response.status_code})."
        try:
            data = response.json()
            if isinstance(data, dict):
                code = str(data["code"]) if data.get("code") is not None else None
                if data.get("request_id") is not None:
                    request_id = str(data["request_id"])
                if data.get("detail"):
                    detail = str(data["detail"])
        except ValueError:
            pass

        if response.status_code == 401:
            raise UnauthorizedCollectionError(
                detail, status_code=response.status_code, code=code, request_id=request_id
            )
        if response.status_code == 404:
            if code == "COLLECTION_NOT_FOUND":
                raise CollectionExpiredOrMissingError(
                    detail, status_code=response.status_code, code=code, request_id=request_id
                )
            raise ResourceNotFoundError(
                detail, status_code=response.status_code, code=code, request_id=request_id
            )
        if response.status_code >= 500:
            safe_detail = detail if code in {"INDEX_BUILD_FAILED", "MODEL_NOT_READY"} else (
                "The backend encountered an internal error."
            )
            raise ApiClientError(
                safe_detail, status_code=response.status_code, code=code, request_id=request_id
            )
        raise ApiClientError(
            detail, status_code=response.status_code, code=code, request_id=request_id
        )

    def check_liveness(self) -> HealthStatus:
        response = self._request("GET", "/health/live")
        self._raise_for_error(response)
        data = self._parse_json(response)
        if "status" not in data:
            raise MalformedApiResponseError("Invalid liveness response from backend.")
        return HealthStatus(status=str(data["status"]))

    def check_readiness(self) -> HealthStatus:
        response = self._request("GET", "/health/ready")
        if response.status_code not in (200, 503):
            self._raise_for_error(response)
        data = self._parse_json(response)
        try:
            return HealthStatus(
                status=str(data["status"]),
                model_name=str(data["model_name"]) if data.get("model_name") is not None else None,
                model_loaded=bool(data["model_loaded"]),
                detail=str(data["detail"]) if data.get("detail") is not None else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise MalformedApiResponseError("Invalid readiness response from backend.") from exc

    def create_collection(self) -> CollectionCredentials:
        response = self._request("POST", "/collections")
        self._raise_for_error(response)
        data = self._parse_json(response)
        try:
            return CollectionCredentials(
                collection_id=str(data["collection_id"]),
                collection_token=str(data["collection_token"]),
                created_at=float(data["created_at"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise MalformedApiResponseError("Invalid collection response from backend.") from exc

    def get_collection(self, collection_id: str, token: str) -> CollectionInfo:
        response = self._request(
            "GET",
            f"/collections/{collection_id}",
            headers=self._auth_headers(token),
        )
        self._raise_for_error(response)
        data = self._parse_json(response)
        try:
            raw_docs = data["documents"]
            if not isinstance(raw_docs, list):
                raise TypeError("documents must be a list")
            return CollectionInfo(
                collection_id=str(data["collection_id"]),
                document_count=int(data["document_count"]),
                passage_count=int(data["passage_count"]),
                total_bytes=int(data["total_bytes"]),
                documents=[_parse_document(item) for item in raw_docs],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise MalformedApiResponseError("Invalid collection summary from backend.") from exc

    def delete_collection(self, collection_id: str, token: str) -> None:
        response = self._request(
            "DELETE",
            f"/collections/{collection_id}",
            headers=self._auth_headers(token),
        )
        self._raise_for_error(response)

    def upload_documents(
        self,
        collection_id: str,
        token: str,
        files: Sequence[tuple[str, bytes]],
    ) -> IngestResult:
        multipart = [
            ("files", (file_name, content, "application/pdf"))
            for file_name, content in files
        ]
        response = self._request(
            "POST",
            f"/collections/{collection_id}/documents",
            headers=self._auth_headers(token),
            files=multipart,
        )
        self._raise_for_error(response)
        data = self._parse_json(response)
        try:
            raw_added = data["added_documents"]
            raw_skipped = data["skipped_duplicates"]
            raw_errors = data["errors"]
            if not (isinstance(raw_added, list) and isinstance(raw_skipped, list) and isinstance(raw_errors, list)):
                raise TypeError("invalid ingestion arrays")
            return IngestResult(
                collection_id=str(data["collection_id"]),
                added_documents=[_parse_document(item) for item in raw_added],
                skipped_duplicates=[str(name) for name in raw_skipped],
                errors=[
                    IngestErrorInfo(file_name=str(err["file_name"]), detail=str(err["detail"]))
                    for err in raw_errors
                ],
                total_documents=int(data["total_documents"]),
                total_passages=int(data["total_passages"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise MalformedApiResponseError("Invalid upload response from backend.") from exc

    def list_documents(self, collection_id: str, token: str) -> list[DocumentSummary]:
        response = self._request(
            "GET",
            f"/collections/{collection_id}/documents",
            headers=self._auth_headers(token),
        )
        self._raise_for_error(response)
        data = self._parse_json(response)
        raw_docs = data.get("documents")
        if not isinstance(raw_docs, list):
            raise MalformedApiResponseError("Invalid document list from backend.")
        return [_parse_document(item) for item in raw_docs]

    def delete_document(self, collection_id: str, token: str, document_id: str) -> tuple[int, int]:
        response = self._request(
            "DELETE",
            f"/collections/{collection_id}/documents/{document_id}",
            headers=self._auth_headers(token),
        )
        self._raise_for_error(response)
        data = self._parse_json(response)
        try:
            return int(data["total_documents"]), int(data["total_passages"])
        except (KeyError, TypeError, ValueError) as exc:
            raise MalformedApiResponseError("Invalid document deletion response from backend.") from exc

    def download_document(self, collection_id: str, token: str, document_id: str) -> tuple[str, bytes]:
        response = self._request(
            "GET",
            f"/collections/{collection_id}/documents/{document_id}/download",
            headers=self._auth_headers(token),
        )
        self._raise_for_error(response)
        file_name = _filename_from_disposition(response.headers.get("content-disposition"))
        return file_name, response.content

    def get_page_preview(
        self,
        collection_id: str,
        token: str,
        document_id: str,
        page_number: int,
        *,
        excerpt: str = "",
        dark: bool = False,
    ) -> PagePreview:
        response = self._request(
            "GET",
            f"/collections/{collection_id}/documents/{document_id}/preview/{page_number}",
            headers=self._auth_headers(token),
            params={"excerpt": excerpt, "dark": str(dark).lower()},
        )
        self._raise_for_error(response)
        matched = response.headers.get("x-excerpt-matched", "false").lower() == "true"
        return PagePreview(image_bytes=response.content, excerpt_matched=matched)

    def search(
        self,
        collection_id: str,
        token: str,
        query: str,
        *,
        k: int = 5,
        methods: Sequence[str] = ("hybrid",),
        include_fields: bool = True,
    ) -> SearchResponseData:
        response = self._request(
            "POST",
            f"/collections/{collection_id}/search",
            headers=self._auth_headers(token),
            json={
                "query": query,
                "k": k,
                "methods": list(methods),
                "include_fields": include_fields,
            },
        )
        self._raise_for_error(response)
        data = self._parse_json(response)
        try:
            raw_results = data["results"]
            if not isinstance(raw_results, dict):
                raise TypeError("results must be a mapping")
            parsed_results: dict[str, list[SearchHit]] = {}
            for method_name, hits in raw_results.items():
                if not isinstance(hits, list):
                    raise TypeError("method hits must be a list")
                parsed_results[str(method_name)] = [_parse_hit(item) for item in hits]
            return SearchResponseData(
                collection_id=str(data["collection_id"]),
                query=str(data["query"]),
                k=int(data["k"]),
                results=parsed_results,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise MalformedApiResponseError("Invalid search response from backend.") from exc

    def evaluate(
        self,
        collection_id: str,
        token: str,
        examples: Sequence[dict[str, Any]],
        *,
        k: int = 5,
        methods: Sequence[str] = ("hybrid", "semantic", "bm25", "tfidf"),
    ) -> EvaluateResponseData:
        response = self._request(
            "POST",
            f"/collections/{collection_id}/evaluate",
            headers=self._auth_headers(token),
            json={
                "k": k,
                "methods": list(methods),
                "examples": list(examples),
            },
        )
        self._raise_for_error(response)
        data = self._parse_json(response)
        try:
            raw_metrics = data["metrics"]
            if not isinstance(raw_metrics, dict):
                raise TypeError("metrics must be a mapping")
            parsed_metrics: dict[str, EvaluationMetrics] = {}
            for method_name, summary in raw_metrics.items():
                if not isinstance(summary, dict):
                    raise TypeError("summary must be a mapping")
                parsed_metrics[str(method_name)] = EvaluationMetrics(
                    precision_at_k=float(summary["precision_at_k"]) if summary.get("precision_at_k") is not None else None,
                    recall_at_k=float(summary["recall_at_k"]) if summary.get("recall_at_k") is not None else None,
                    mrr=float(summary["mrr"]) if summary.get("mrr") is not None else None,
                    ndcg_at_k=float(summary["ndcg_at_k"]) if summary.get("ndcg_at_k") is not None else None,
                    map_at_k=float(summary["map_at_k"]) if summary.get("map_at_k") is not None else None,
                    hit_rate_at_k=float(summary["hit_rate_at_k"]) if summary.get("hit_rate_at_k") is not None else None,
                    mean_latency_ms=float(summary["mean_latency_ms"]) if summary.get("mean_latency_ms") is not None else None,
                    p50_latency_ms=float(summary["p50_latency_ms"]) if summary.get("p50_latency_ms") is not None else None,
                    p95_latency_ms=float(summary["p95_latency_ms"]) if summary.get("p95_latency_ms") is not None else None,
                )
            return EvaluateResponseData(
                collection_id=str(data["collection_id"]),
                k=int(data["k"]),
                query_count=int(data["query_count"]),
                metrics=parsed_metrics,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise MalformedApiResponseError("Invalid evaluation response from backend.") from exc

    def get_latest_benchmark(self) -> dict[str, Any] | None:
        """Fetch the pre-generated benchmark JSON artifact, returning None if absent."""
        response = self._request("GET", "/benchmarks/latest")
        if response.status_code == 404:
            return None
        self._raise_for_error(response)
        return self._parse_json(response)
