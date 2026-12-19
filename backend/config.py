"""Centralized application settings loaded from environment variables and .env."""
from functools import lru_cache
import json
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


class Settings(BaseSettings):
    """Runtime configuration for DocuMind backend services."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    MAX_UPLOAD_MB: int = Field(default=20, ge=1)
    MAX_PDF_PAGES: int = Field(default=500, ge=1)
    CHUNK_WORDS: int = Field(default=180, ge=20)
    CHUNK_OVERLAP_WORDS: int = Field(default=40, ge=0)
    COLLECTION_TTL_SECONDS: int = Field(default=3600, ge=1)
    MAX_COLLECTIONS: int = Field(default=100, ge=1)
    MAX_COLLECTION_BYTES: int = Field(default=100 * 1024 * 1024, ge=1)
    MODEL_CACHE_DIR: Path | None = Field(
        default=None,
        validation_alias=AliasChoices("MODEL_CACHE_DIR", "HF_HOME"),
    )
    API_PREFIX: str = "/api/v1"
    BM25_K1: float = Field(default=1.5, gt=0)
    BM25_B: float = Field(default=0.75, ge=0.0, le=1.0)
    RRF_K: int = Field(default=60, ge=1)
    LOG_LEVEL: str = "INFO"
    MAX_UPLOAD_FILES: int = Field(default=20, ge=1, le=200)
    MAX_DOCUMENTS_PER_COLLECTION: int = Field(default=50, ge=1, le=1000)
    MAX_JSON_BODY_BYTES: int = Field(default=1024 * 1024, ge=1024)
    CORS_ORIGINS: list[str] = Field(default_factory=list)
    DOCUMIND_DATA_DIR: Path = Path("data")
    DOCUMIND_DATABASE_PATH: Path | None = None
    DOCUMIND_DOCUMENTS_DIR: Path | None = None
    TTL_PERSIST_INTERVAL_SECONDS: float = Field(default=30.0, ge=0.0)
    BENCHMARK_RESULTS_PATH: Path = Path("benchmarks/results/latest_benchmark.json")

    @field_validator("MODEL_NAME")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("MODEL_NAME must not be empty")
        return cleaned

    @field_validator("DOCUMIND_DATA_DIR", mode="before")
    @classmethod
    def _validate_data_dir(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValueError("DOCUMIND_DATA_DIR must not be empty")
            return Path(cleaned)
        return value

    @field_validator("MODEL_CACHE_DIR", "DOCUMIND_DATABASE_PATH", "DOCUMIND_DOCUMENTS_DIR", mode="before")
    @classmethod
    def _normalize_optional_path(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("API_PREFIX")
    @classmethod
    def _validate_api_prefix(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or not cleaned.startswith("/"):
            raise ValueError("API_PREFIX must start with '/'")
        if len(cleaned) > 1:
            cleaned = cleaned.rstrip("/")
        return cleaned

    @field_validator("LOG_LEVEL")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if cleaned not in _VALID_LOG_LEVELS:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(_VALID_LOG_LEVELS)}")
        return cleaned

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                return json.loads(stripped)
            return [item.strip() for item in stripped.split(",") if item.strip()]
        return value

    @model_validator(mode="after")
    def _validate_chunking_and_storage(self) -> "Settings":
        if self.CHUNK_OVERLAP_WORDS >= self.CHUNK_WORDS:
            raise ValueError("CHUNK_OVERLAP_WORDS must be smaller than CHUNK_WORDS")
        if self.DOCUMIND_DATABASE_PATH is None:
            self.DOCUMIND_DATABASE_PATH = self.DOCUMIND_DATA_DIR / "documind.db"
        if self.DOCUMIND_DOCUMENTS_DIR is None:
            self.DOCUMIND_DOCUMENTS_DIR = self.DOCUMIND_DATA_DIR / "documents"
        if self.DOCUMIND_DATABASE_PATH.resolve() == self.DOCUMIND_DOCUMENTS_DIR.resolve():
            raise ValueError("DOCUMIND_DATABASE_PATH and DOCUMIND_DOCUMENTS_DIR must be distinct paths")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
