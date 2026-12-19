"""Frontend configuration referencing shared backend settings for common values."""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.config import Settings as BackendSettings
from backend.config import get_settings as get_backend_settings


class FrontendSettings(BaseSettings):
    """Runtime settings for the Streamlit frontend client."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    BACKEND_URL: str = "http://localhost:8000"
    REQUEST_TIMEOUT_SECONDS: float = Field(default=60.0, gt=0)

    @field_validator("BACKEND_URL")
    @classmethod
    def _validate_backend_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned or not (cleaned.startswith("http://") or cleaned.startswith("https://")):
            raise ValueError("BACKEND_URL must start with 'http://' or 'https://'")
        return cleaned

    @property
    def shared(self) -> BackendSettings:
        return get_backend_settings()

    @property
    def API_PREFIX(self) -> str:
        return self.shared.API_PREFIX

    @property
    def MODEL_NAME(self) -> str:
        return self.shared.MODEL_NAME

    @property
    def MAX_UPLOAD_MB(self) -> int:
        return self.shared.MAX_UPLOAD_MB

    @property
    def MAX_PDF_PAGES(self) -> int:
        return self.shared.MAX_PDF_PAGES


@lru_cache(maxsize=1)
def get_frontend_settings() -> FrontendSettings:
    """Return a cached FrontendSettings instance."""
    return FrontendSettings()
