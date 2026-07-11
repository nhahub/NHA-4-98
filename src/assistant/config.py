"""Application configuration loaded from environment variables (.env supported)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """All runtime configuration. Every field can be overridden via .env."""

    # Models
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY", ""))
    groq_model: str = field(
        default_factory=lambda: _env("GROQ_MODEL", "llama-3.3-70b-versatile")
    )
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))

    # Data & index
    catalog_path: Path = field(
        default_factory=lambda: Path(
            _env("CATALOG_PATH", str(_PROJECT_ROOT / "data" / "products.json"))
        )
    )
    index_dir: Path = field(
        default_factory=lambda: Path(
            _env("INDEX_DIR", str(_PROJECT_ROOT / "data" / "index"))
        )
    )

    # Retrieval
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))

    # Generation
    max_tokens: int = field(default_factory=lambda: _env_int("MAX_TOKENS", 1024))
    temperature: float = field(default_factory=lambda: _env_float("TEMPERATURE", 0.7))
    max_history_turns: int = field(
        default_factory=lambda: _env_int("MAX_HISTORY_TURNS", 6)
    )

    # Server
    host: str = field(default_factory=lambda: _env("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env_int("PORT", 7860))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached, process-wide settings instance."""
    return Settings()


def setup_logging() -> None:
    """Configure root logging once, honouring LOG_LEVEL."""
    logging.basicConfig(
        level=get_settings().log_level.upper(),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
