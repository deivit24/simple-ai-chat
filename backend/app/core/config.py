"""Typed application settings, read from environment variables."""

import os
from functools import cached_property
from typing import Literal

from pydantic import EmailStr, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_INSECURE = "changethis"
# Direct mode (no LLM_API_BASE) needs at least one of these for LiteLLM to reach a provider.
# Extend it if you call another provider directly.
_PROVIDER_CREDENTIALS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "AZURE_API_KEY",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "COHERE_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_PROFILE",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "OLLAMA_API_BASE",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    ENVIRONMENT: Literal["local", "test", "production"] = "local"
    PROJECT_NAME: str = "Simple AI Chat"
    API_V1_PREFIX: str = "/api/v1"

    # Security
    SECRET_KEY: str = _INSECURE
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    REFRESH_TOKEN_EXPIRE_DAYS: int = 14
    EMAIL_VERIFY_TOKEN_EXPIRE_HOURS: int = 48
    PASSWORD_RESET_TOKEN_EXPIRE_MINUTES: int = 60
    WORKSPACE_INVITE_EXPIRE_DAYS: int = 7
    REQUIRE_EMAIL_VERIFICATION: bool = True

    # Rate limiting (auth endpoints per IP, chat endpoints per user)
    RATE_LIMIT_ENABLED: bool = True
    CHAT_MESSAGES_PER_MINUTE: int = 20

    # URLs
    FRONTEND_URL: str = "http://localhost:5173"
    BACKEND_CORS_ORIGINS: list[str] = ["http://localhost:5173"]

    # Database
    POSTGRES_HOST: str = "postgres"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = _INSECURE
    POSTGRES_DB: str = "app"

    # Redis / Celery
    REDIS_URL: str = "redis://redis:6379/0"
    CELERY_BROKER_URL: str = "redis://redis:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://redis:6379/2"

    # Email
    EMAIL_BACKEND: Literal["smtp", "console", "memory"] = "smtp"
    SMTP_HOST: str = "mailpit"
    SMTP_PORT: int = 1025
    SMTP_USER: str | None = None
    SMTP_PASSWORD: str | None = None
    SMTP_STARTTLS: bool = False
    SMTP_SSL: bool = False
    EMAILS_FROM: EmailStr = "noreply@example.com"

    # S3 / MinIO (leave S3_ENDPOINT_URL empty to use AWS S3)
    S3_ENDPOINT_URL: str | None = None
    S3_PUBLIC_ENDPOINT_URL: str | None = None
    S3_ACCESS_KEY: str | None = None
    S3_SECRET_KEY: str | None = None
    S3_REGION: str = "us-east-1"
    S3_BUCKET: str = "media"

    # LLM (LiteLLM). Every model call goes through app/core/llm.py.
    LLM_API_BASE: str | None = None  # LiteLLM proxy URL; None = call providers directly
    LLM_API_KEY: str | None = None  # proxy master or virtual key
    LLM_CHAT_MODEL: str = "gpt-4o-mini"
    LLM_TITLE_MODEL: str = "gpt-4o-mini"
    LLM_EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSIONS: int = 1536
    LLM_ALLOWED_MODELS: list[str] = []  # empty = whatever the proxy's /v1/models returns
    LLM_REQUEST_TIMEOUT: float = 120
    LLM_MAX_RETRIES: int = 2
    LLM_CONTEXT_WINDOW: int = 8192  # fallback when LiteLLM doesn't know the model
    LLM_RESPONSE_TOKENS: int = 2048  # kept free in the context window for the answer
    RAG_TOP_K: int = 8  # passages retrieved per question
    # Cosine similarity floor for vector matches (0 = off). Hybrid keyword matches skip it.
    RAG_MIN_SCORE: float = 0.0
    RAG_CONTEXT_TOKENS: int = 3000  # prompt budget for retrieved passages; the rest is history
    RAG_HYBRID_SEARCH: bool = True
    RERANK_MODEL: str | None = None  # set to rerank retrieved chunks (through the proxy's /rerank)
    # Rewrite follow-ups ("and the second one?") into a standalone search query with
    # LLM_TITLE_MODEL before retrieval. Better recall in long chats, one more completion each.
    RAG_REWRITE_QUESTIONS: bool = False
    CHUNK_TOKENS: int = 800
    CHUNK_OVERLAP_TOKENS: int = 100
    EMBEDDING_BATCH_SIZE: int = 64  # texts per embedding request
    MAX_UPLOAD_MB: int = 25

    @computed_field  # type: ignore[prop-decorator]
    @cached_property
    def DATABASE_URL(self) -> str:
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @field_validator("LLM_API_BASE")
    @classmethod
    def _strip_trailing_slash(cls, value: str | None) -> str | None:
        return value.rstrip("/") if value else None

    @model_validator(mode="after")
    def _refuse_insecure_production(self) -> "Settings":
        if self.ENVIRONMENT == "production":
            for name in ("SECRET_KEY", "POSTGRES_PASSWORD"):
                if getattr(self, name) == _INSECURE:
                    raise ValueError(f"{name} must be changed in production")
            if not self.LLM_API_BASE and not any(os.environ.get(k) for k in _PROVIDER_CREDENTIALS):
                raise ValueError(
                    "Set LLM_API_BASE (LiteLLM proxy) or a provider key such as OPENAI_API_KEY "
                    "in production"
                )
        return self


settings = Settings()
