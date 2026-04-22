"""Observability helpers — builds LangChain callback handlers for Langfuse and Langsmith."""

from __future__ import annotations

import os

import structlog
from langchain_core.callbacks import BaseCallbackHandler

log = structlog.get_logger(__name__)

__all__ = ["build_callbacks", "configure_langsmith"]


def build_callbacks() -> list[BaseCallbackHandler]:
    """Return a list of active LangChain callback handlers based on env config.

    Langfuse is enabled when LANGFUSE_PUBLIC_KEY + LANGFUSE_SECRET_KEY are set.
    Langsmith is enabled via LANGCHAIN_TRACING_V2=true (handled by LangChain core).
    """
    callbacks: list[BaseCallbackHandler] = []

    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")

    if public_key and secret_key:
        try:
            from langfuse.callback import CallbackHandler as LangfuseCallbackHandler  # type: ignore[import]

            handler = LangfuseCallbackHandler(
                public_key=public_key,
                secret_key=secret_key,
                host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
                session_id=os.getenv("LANGFUSE_SESSION_ID"),
                release=os.getenv("APP_VERSION", "1.0.0"),
            )
            callbacks.append(handler)
            log.info("observability.langfuse_enabled")
        except ImportError:
            log.warning(
                "observability.langfuse_import_failed",
                hint="pip install langfuse",
            )

    return callbacks


def configure_langsmith() -> None:
    """Ensure Langsmith env vars are exported so LangChain picks them up automatically."""
    if os.getenv("LANGCHAIN_API_KEY") and os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true":
        os.environ.setdefault("LANGCHAIN_PROJECT", os.getenv("LANGCHAIN_PROJECT", "a2a-case-classifier"))
        os.environ.setdefault("LANGCHAIN_ENDPOINT", os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com"))
        log.info(
            "observability.langsmith_enabled",
            project=os.environ["LANGCHAIN_PROJECT"],
        )
