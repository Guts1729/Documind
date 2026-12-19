"""Structured logging configuration and request correlation ID context."""
from __future__ import annotations

from contextvars import ContextVar
import logging
import re
import uuid


request_id_var: ContextVar[str] = ContextVar("documind_request_id", default="-")

_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def sanitize_request_id(raw_value: str | None) -> str:
    """Return a validated incoming request ID or generate a fresh hex UUID."""
    if raw_value:
        candidate = raw_value.strip()
        if _SAFE_REQUEST_ID.fullmatch(candidate):
            return candidate
    return uuid.uuid4().hex


class RequestIdFilter(logging.Filter):
    """Attach the active request correlation ID to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure idempotent structured logging for the DocuMind backend."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    package_logger = logging.getLogger("documind")
    package_logger.setLevel(numeric_level)

    if not any(getattr(handler, "_documind_handler", False) for handler in package_logger.handlers):
        handler = logging.StreamHandler()
        handler._documind_handler = True  # type: ignore[attr-defined]
        handler.addFilter(RequestIdFilter())
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s [%(name)s] [req=%(request_id)s] %(message)s"
            )
        )
        package_logger.addHandler(handler)
    else:
        for handler in package_logger.handlers:
            if not any(isinstance(f, RequestIdFilter) for f in handler.filters):
                handler.addFilter(RequestIdFilter())
    package_logger.propagate = False
