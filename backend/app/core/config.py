"""Application core configuration and environment settings."""

import os
from typing import List, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables from .env file at the project root or backend root
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), ".env"))
load_dotenv()


def _parse_cors_origins() -> List[str]:
    """Parse CORS_ORIGINS env var or return local development defaults."""
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ]


class Settings(BaseModel):
    """Central configuration loaded from environment variables and .env file."""

    ENVIRONMENT: str = Field(default_factory=lambda: os.getenv("ENVIRONMENT", "development"))
    PORT: int = Field(default_factory=lambda: int(os.getenv("PORT", "8000")))
    HOST: str = Field(default_factory=lambda: os.getenv("HOST", "127.0.0.1"))

    # Optional simple demo API Key. If empty or None, auth checking is DISABLED.
    API_KEY: Optional[str] = Field(default_factory=lambda: os.getenv("API_KEY") or None)

    # Database connection URL (defaults to local SQLite database in backend/data/)
    DATABASE_URL: str = Field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./data/copilot.db"))

    # CORS origins permitted to query API (override with comma-separated CORS_ORIGINS env var)
    CORS_ORIGINS: List[str] = Field(default_factory=_parse_cors_origins)

    # LLM Settings (Phase 5)
    LLM_PROVIDER: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "none"))
    LLM_BASE_URL: str = Field(
        default_factory=lambda: os.getenv(
            "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
        )
    )
    LLM_API_KEY: Optional[str] = Field(default_factory=lambda: os.getenv("LLM_API_KEY") or None)
    LLM_MODEL: Optional[str] = Field(default_factory=lambda: os.getenv("LLM_MODEL") or None)
    LLM_TIMEOUT_SECONDS: int = Field(default_factory=lambda: int(os.getenv("LLM_TIMEOUT_SECONDS", "20")))
    LLM_MAX_CALLS_PER_HOUR: int = Field(
        default_factory=lambda: int(os.getenv("LLM_MAX_CALLS_PER_HOUR", "30"))
    )
    MIN_RETRIEVAL_SCORE: float = Field(
        default_factory=lambda: float(os.getenv("MIN_RETRIEVAL_SCORE", "0.25"))
    )


settings = Settings()
