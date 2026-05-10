"""Runtime configuration for the local RAG CLI."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from app.constants import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_KEEP_ALIVE,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_TOP_K,
    ENV_CORPUS_PATH,
    ENV_EMBEDDING_MODEL,
    ENV_OLLAMA_HOST,
    ENV_OLLAMA_KEEP_ALIVE,
    LOG_FORMAT,
    LOG_LEVEL_NAME,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AppConfig:
    """Configuration values resolved from defaults and environment variables."""

    corpus_path: Path
    embedding_model: str
    ollama_url: str
    ollama_keep_alive: str | int
    request_timeout: int
    top_k: int

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Build app configuration from environment variables and defaults."""
        return cls(
            corpus_path=Path(os.getenv(ENV_CORPUS_PATH, str(DEFAULT_CORPUS_PATH))),
            embedding_model=os.getenv(ENV_EMBEDDING_MODEL, DEFAULT_EMBEDDING_MODEL),
            ollama_url=os.getenv(ENV_OLLAMA_HOST, DEFAULT_OLLAMA_HOST),
            ollama_keep_alive=parse_keep_alive(os.getenv(ENV_OLLAMA_KEEP_ALIVE)),
            request_timeout=DEFAULT_REQUEST_TIMEOUT_SECONDS,
            top_k=DEFAULT_TOP_K,
        )


def parse_keep_alive(value: str | int | None) -> str | int:
    """Return Ollama keep_alive with the indefinite value as a real integer."""
    if value is None or value == "":
        return DEFAULT_OLLAMA_KEEP_ALIVE
    if isinstance(value, int):
        return value

    value = value.strip()
    if value == str(DEFAULT_OLLAMA_KEEP_ALIVE):
        return DEFAULT_OLLAMA_KEEP_ALIVE
    return value


def configure_logging() -> None:
    """Configure concise CLI logging to stderr."""
    logging.basicConfig(level=LOG_LEVEL_NAME, format=LOG_FORMAT)
