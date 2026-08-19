"""Centralized, validated configuration."""
import os
from dataclasses import dataclass


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Config:
    openai_api_key: str
    openai_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    escalation_threshold: float = 0.35
    persist_dir: str = "chroma_db"
    collection_name: str = "support_kb"

    @classmethod
    def load(cls) -> "Config":
        if not os.environ.get("OPENAI_API_KEY"):
            raise ConfigError(
                "Missing required environment variable: OPENAI_API_KEY. "
                "Copy .env.example to .env and fill it in."
            )
        threshold_raw = os.environ.get("ESCALATION_CONFIDENCE_THRESHOLD", "0.35")
        try:
            threshold = float(threshold_raw)
        except ValueError:
            raise ConfigError(
                f"ESCALATION_CONFIDENCE_THRESHOLD must be a number, got {threshold_raw!r}"
            )
        return cls(
            openai_api_key=os.environ["OPENAI_API_KEY"],
            openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            embedding_model=os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small"),
            escalation_threshold=threshold,
        )
