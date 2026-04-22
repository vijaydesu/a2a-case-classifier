"""Plug-and-play LLM factory — selects provider from LLM_PROVIDER env var."""

from __future__ import annotations

import os
from typing import Any

import structlog
from langchain_core.language_models.chat_models import BaseChatModel

from exceptions import ConfigurationError
from observability.callbacks import build_callbacks, configure_langsmith

log = structlog.get_logger(__name__)

__all__ = ["LLMProviderFactory"]

_PROVIDER_REQUIREMENTS: dict[str, list[str]] = {
    "azure_openai": [
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_DEPLOYMENT_NAME",
        "AZURE_OPENAI_API_VERSION",
    ],
    "openai": ["OPENAI_API_KEY", "OPENAI_MODEL"],
    "anthropic": ["ANTHROPIC_API_KEY", "ANTHROPIC_MODEL"],
    "gemini": ["GOOGLE_API_KEY", "GEMINI_MODEL"],
    "bedrock": [
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_REGION",
        "BEDROCK_MODEL_ID",
    ],
    "ollama": ["OLLAMA_BASE_URL", "OLLAMA_MODEL"],
}


class LLMProviderFactory:
    """Factory that instantiates the appropriate LangChain chat model."""

    @classmethod
    def create(cls, provider: str | None = None) -> BaseChatModel:
        """Return a configured BaseChatModel for the given provider.

        Args:
            provider: Provider key string. Falls back to LLM_PROVIDER env var,
                      then defaults to 'anthropic'.

        Raises:
            ConfigurationError: If required env vars for the provider are missing.
            ValueError: If provider key is unrecognised.
        """
        configure_langsmith()

        provider = provider or os.getenv("LLM_PROVIDER", "anthropic")
        provider = provider.lower().strip()

        cls._validate_env(provider)

        temperature = float(os.getenv("LLM_TEMPERATURE", "0.0"))
        max_tokens_raw = os.getenv("LLM_MAX_TOKENS")
        max_tokens: int | None = int(max_tokens_raw) if max_tokens_raw else None
        callbacks = build_callbacks()

        common: dict[str, Any] = {"temperature": temperature}
        if max_tokens:
            common["max_tokens"] = max_tokens
        if callbacks:
            common["callbacks"] = callbacks

        llm = cls._build(provider, common)
        log.info(
            "llm.provider_loaded",
            provider=provider,
            model=cls._model_name(provider),
            temperature=temperature,
        )
        return llm

    # ── private ─────────────────────────────────────────────────────────────

    @classmethod
    def _validate_env(cls, provider: str) -> None:
        if provider not in _PROVIDER_REQUIREMENTS:
            raise ValueError(
                f"Unknown provider '{provider}'. "
                f"Supported: {list(_PROVIDER_REQUIREMENTS.keys())}"
            )
        missing = [v for v in _PROVIDER_REQUIREMENTS[provider] if not os.getenv(v)]
        if missing:
            raise ConfigurationError(missing_vars=missing, provider=provider)

    @classmethod
    def _model_name(cls, provider: str) -> str:
        mapping = {
            "azure_openai": os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", ""),
            "openai": os.getenv("OPENAI_MODEL", ""),
            "anthropic": os.getenv("ANTHROPIC_MODEL", ""),
            "gemini": os.getenv("GEMINI_MODEL", ""),
            "bedrock": os.getenv("BEDROCK_MODEL_ID", ""),
            "ollama": os.getenv("OLLAMA_MODEL", ""),
        }
        return mapping.get(provider, "unknown")

    @classmethod
    def _build(cls, provider: str, common: dict[str, Any]) -> BaseChatModel:
        match provider:
            case "azure_openai":
                from langchain_openai import AzureChatOpenAI

                return AzureChatOpenAI(
                    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
                    openai_api_key=os.environ["AZURE_OPENAI_API_KEY"],  # type: ignore[arg-type]
                    openai_api_version=os.environ["AZURE_OPENAI_API_VERSION"],
                    **common,
                )

            case "openai":
                from langchain_openai import ChatOpenAI

                return ChatOpenAI(
                    api_key=os.environ["OPENAI_API_KEY"],  # type: ignore[arg-type]
                    model=os.environ["OPENAI_MODEL"],
                    **common,
                )

            case "anthropic":
                from langchain_anthropic import ChatAnthropic

                return ChatAnthropic(
                    api_key=os.environ["ANTHROPIC_API_KEY"],  # type: ignore[arg-type]
                    model=os.environ["ANTHROPIC_MODEL"],
                    **common,
                )

            case "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI

                return ChatGoogleGenerativeAI(
                    google_api_key=os.environ["GOOGLE_API_KEY"],  # type: ignore[arg-type]
                    model=os.environ["GEMINI_MODEL"],
                    **common,
                )

            case "bedrock":
                from langchain_aws import ChatBedrock

                return ChatBedrock(
                    credentials_profile_name=None,
                    region_name=os.environ["AWS_REGION"],
                    model_id=os.environ["BEDROCK_MODEL_ID"],
                    model_kwargs={
                        "temperature": common.get("temperature", 0.0),
                        **({"max_tokens": common["max_tokens"]} if common.get("max_tokens") else {}),
                    },
                    callbacks=common.get("callbacks"),
                )

            case "ollama":
                from langchain_ollama import ChatOllama

                return ChatOllama(
                    base_url=os.environ["OLLAMA_BASE_URL"],
                    model=os.environ["OLLAMA_MODEL"],
                    **common,
                )

            case _:
                raise ValueError(f"Unhandled provider '{provider}'")
