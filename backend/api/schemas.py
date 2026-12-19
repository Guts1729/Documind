"""Pydantic request and response schemas for the DocuMind HTTP API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


RetrievalMethod = Literal["semantic", "tfidf", "bm25", "hybrid"]


class ErrorResponse(BaseModel):
    detail: str
    code: str
    request_id: str | None = None


class LivenessResponse(BaseModel):
    status: Literal["live"]


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    model_name: str
    model_loaded: bool
    detail: str | None = None
    recovery_status: Literal["pending", "recovering", "ready", "failed"] = "ready"
    recovered_collections: int = 0
    quarantined_documents: int = 0
    failed_collections: int = 0


class ModelRetryResponse(BaseModel):
    retry_started: bool
    status: Literal["ready", "not_ready"]
    model_name: str
    model_loaded: bool
    detail: str | None = None
    recovery_status: Literal["pending", "recovering", "ready", "failed"] = "ready"
    recovered_collections: int = 0
    quarantined_documents: int = 0
    failed_collections: int = 0


class CollectionCreateResponse(BaseModel):
    collection_id: str
    collection_token: str
    created_at: float


class DocumentInfo(BaseModel):
    document_id: str
    file_name: str
    original_name: str
    page_count: int
    size_bytes: int
    passage_count: int
    created_at: float


class CollectionSummaryResponse(BaseModel):
    collection_id: str
    document_count: int
    passage_count: int
    total_bytes: int
    documents: list[DocumentInfo]


class DocumentListResponse(BaseModel):
    collection_id: str
    documents: list[DocumentInfo]


class IngestErrorItem(BaseModel):
    file_name: str
    detail: str


class IngestDocumentsResponse(BaseModel):
    collection_id: str
    added_documents: list[DocumentInfo]
    skipped_duplicates: list[str]
    errors: list[IngestErrorItem]
    total_documents: int
    total_passages: int


class DocumentDeleteResponse(BaseModel):
    collection_id: str
    deleted_document_id: str
    total_documents: int
    total_passages: int


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    methods: list[RetrievalMethod] = Field(default=["hybrid"], min_length=1)
    include_fields: bool = True

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty")
        return cleaned


class RelevantFieldSchema(BaseModel):
    label: str
    value: str


class SearchHitSchema(BaseModel):
    passage_id: str
    document_id: str
    file_name: str
    page_number: int
    text: str
    score: float
    rank: int
    method: str
    excerpt: str
    fields: list[RelevantFieldSchema]


class SearchResponse(BaseModel):
    collection_id: str
    query: str
    k: int
    results: dict[str, list[SearchHitSchema]]


class RelevantTargetSchema(BaseModel):
    file: str = Field(..., min_length=1)
    page: int | None = Field(default=None, ge=1)
    passage_id: str | None = Field(default=None, min_length=1)
    relevance: float | None = Field(default=None, ge=0)

    @field_validator("file")
    @classmethod
    def _validate_file(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("file must not be empty")
        return cleaned


class EvalExampleSchema(BaseModel):
    query: str = Field(..., min_length=1)
    relevant: list[RelevantTargetSchema] = Field(..., min_length=1)

    @field_validator("query")
    @classmethod
    def _validate_eval_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty")
        return cleaned


class EvaluateRequest(BaseModel):
    k: int = Field(default=5, ge=1, le=50)
    methods: list[RetrievalMethod] = Field(
        default=["hybrid", "semantic", "bm25", "tfidf"],
        min_length=1,
    )
    examples: list[EvalExampleSchema] = Field(..., min_length=1)


class EvaluationSummarySchema(BaseModel):
    precision_at_k: float | None
    recall_at_k: float | None
    mrr: float | None
    ndcg_at_k: float | None = None
    map_at_k: float | None = None
    hit_rate_at_k: float | None = None
    mean_latency_ms: float | None = None
    p50_latency_ms: float | None = None
    p95_latency_ms: float | None = None


class EvaluateResponse(BaseModel):
    collection_id: str
    k: int
    query_count: int
    metrics: dict[str, EvaluationSummarySchema]
