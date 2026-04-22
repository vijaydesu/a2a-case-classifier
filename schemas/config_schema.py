"""Pydantic BaseSettings model — all env-var configuration with type hints."""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ["Settings", "get_settings"]


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM (generic) ──────────────────────────────────────────────────────
    llm_provider: str = Field(default="anthropic", description="Active LLM provider key")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int | None = Field(default=None)

    # ── Anthropic ──────────────────────────────────────────────────────────
    anthropic_api_key: str | None = Field(default=None)
    anthropic_model: str = Field(default="claude-sonnet-4-6")

    # ── OpenAI ─────────────────────────────────────────────────────────────
    openai_api_key: str | None = Field(default=None)
    openai_model: str = Field(default="gpt-4o")

    # ── Azure OpenAI ───────────────────────────────────────────────────────
    azure_openai_api_key: str | None = Field(default=None)
    azure_openai_endpoint: str | None = Field(default=None)
    azure_openai_deployment_name: str | None = Field(default=None)
    azure_openai_api_version: str = Field(default="2024-02-01")

    # ── Google Gemini ──────────────────────────────────────────────────────
    google_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-1.5-pro")

    # ── AWS Bedrock ────────────────────────────────────────────────────────
    aws_access_key_id: str | None = Field(default=None)
    aws_secret_access_key: str | None = Field(default=None)
    aws_region: str = Field(default="us-east-1")
    bedrock_model_id: str | None = Field(default=None)

    # ── Ollama ─────────────────────────────────────────────────────────────
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3")

    # ── Salesforce ─────────────────────────────────────────────────────────
    sf_client_id: str | None = Field(default=None)
    sf_client_secret: str | None = Field(default=None)
    sf_instance_url: str | None = Field(default=None)
    sf_api_version: str = Field(default="v59.0")
    sf_webhook_secret: str | None = Field(default=None)

    # ── App ────────────────────────────────────────────────────────────────
    app_version: str = Field(default="1.0.0")
    confidence_threshold: float = Field(default=0.70, ge=0.0, le=1.0)

    # ── Langfuse ───────────────────────────────────────────────────────────
    langfuse_public_key: str | None = Field(default=None)
    langfuse_secret_key: str | None = Field(default=None)
    langfuse_host: str = Field(default="https://cloud.langfuse.com")

    # ── Langsmith ──────────────────────────────────────────────────────────
    langchain_tracing_v2: str = Field(default="false")
    langchain_api_key: str | None = Field(default=None)
    langchain_project: str = Field(default="a2a-case-classifier")
    langchain_endpoint: str = Field(default="https://api.smith.langchain.com")

    @field_validator("llm_provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        allowed = {"azure_openai", "openai", "anthropic", "gemini", "bedrock", "ollama"}
        if v not in allowed:
            raise ValueError(f"llm_provider must be one of {allowed}, got '{v}'")
        return v


_settings_instance: Settings | None = None


def get_settings() -> Settings:
    """Return a cached Settings singleton."""
    global _settings_instance
    if _settings_instance is None:
        _settings_instance = Settings()
    return _settings_instance
