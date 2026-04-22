"""Tests for LLMProviderFactory — all 6 providers, missing vars, error paths."""

from __future__ import annotations

import pytest

from exceptions import ConfigurationError


# ── Helpers ───────────────────────────────────────────────────────────────────

def _set_provider_env(monkeypatch, provider: str, overrides: dict | None = None) -> None:
    env_map = {
        "azure_openai": {
            "LLM_PROVIDER": "azure_openai",
            "AZURE_OPENAI_API_KEY": "fake-azure-key",
            "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
            "AZURE_OPENAI_DEPLOYMENT_NAME": "gpt-4o-deploy",
            "AZURE_OPENAI_API_VERSION": "2024-02-01",
        },
        "openai": {
            "LLM_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-fake-openai",
            "OPENAI_MODEL": "gpt-4o",
        },
        "anthropic": {
            "LLM_PROVIDER": "anthropic",
            "ANTHROPIC_API_KEY": "sk-ant-fake",
            "ANTHROPIC_MODEL": "claude-sonnet-4-6",
        },
        "gemini": {
            "LLM_PROVIDER": "gemini",
            "GOOGLE_API_KEY": "AIza-fake",
            "GEMINI_MODEL": "gemini-1.5-pro",
        },
        "bedrock": {
            "LLM_PROVIDER": "bedrock",
            "AWS_ACCESS_KEY_ID": "AKIAFAKE",
            "AWS_SECRET_ACCESS_KEY": "fakeSecret",
            "AWS_REGION": "us-east-1",
            "BEDROCK_MODEL_ID": "anthropic.claude-3-5-sonnet-20241022-v2:0",
        },
        "ollama": {
            "LLM_PROVIDER": "ollama",
            "OLLAMA_BASE_URL": "http://localhost:11434",
            "OLLAMA_MODEL": "llama3",
        },
    }
    for key, value in (env_map[provider] | (overrides or {})).items():
        monkeypatch.setenv(key, value)


# ── Provider class mapping ────────────────────────────────────────────────────

_EXPECTED_CLASSES = {
    "azure_openai": "AzureChatOpenAI",
    "openai": "ChatOpenAI",
    "anthropic": "ChatAnthropic",
    "gemini": "ChatGoogleGenerativeAI",
    "bedrock": "ChatBedrock",
    "ollama": "ChatOllama",
}


@pytest.mark.parametrize("provider", list(_EXPECTED_CLASSES.keys()))
def test_factory_returns_correct_class(monkeypatch, provider: str) -> None:
    """Factory should return the correct LangChain class for each provider."""
    _set_provider_env(monkeypatch, provider)

    # Patch out actual LangChain constructors to avoid network calls
    import unittest.mock as mock
    import sys

    # Build a fake module structure so imports succeed without real SDKs
    fake_class = mock.MagicMock(__name__=_EXPECTED_CLASSES[provider])
    fake_instance = mock.MagicMock()
    fake_class.return_value = fake_instance

    module_map = {
        "azure_openai": ("langchain_openai", "AzureChatOpenAI"),
        "openai": ("langchain_openai", "ChatOpenAI"),
        "anthropic": ("langchain_anthropic", "ChatAnthropic"),
        "gemini": ("langchain_google_genai", "ChatGoogleGenerativeAI"),
        "bedrock": ("langchain_aws", "ChatBedrock"),
        "ollama": ("langchain_ollama", "ChatOllama"),
    }
    mod_name, cls_name = module_map[provider]

    with mock.patch(f"{mod_name}.{cls_name}", fake_class, create=True):
        with mock.patch.dict(sys.modules, {mod_name: mock.MagicMock(**{cls_name: fake_class})}):
            from llm.provider_factory import LLMProviderFactory

            result = LLMProviderFactory.create(provider)

    assert result is fake_instance


@pytest.mark.parametrize("provider,missing_var", [
    ("openai", "OPENAI_API_KEY"),
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("azure_openai", "AZURE_OPENAI_API_KEY"),
    ("bedrock", "AWS_ACCESS_KEY_ID"),
])
def test_factory_raises_config_error_for_missing_vars(
    monkeypatch, provider: str, missing_var: str
) -> None:
    """ConfigurationError should be raised when a required env var is absent."""
    _set_provider_env(monkeypatch, provider)
    monkeypatch.delenv(missing_var, raising=False)

    from llm.provider_factory import LLMProviderFactory

    with pytest.raises(ConfigurationError) as exc_info:
        LLMProviderFactory.create(provider)

    assert missing_var in exc_info.value.missing_vars
    assert exc_info.value.provider == provider


def test_factory_raises_for_unknown_provider(monkeypatch) -> None:
    """ValueError should be raised for an unrecognised provider key."""
    monkeypatch.setenv("LLM_PROVIDER", "unknown_provider")

    from llm.provider_factory import LLMProviderFactory

    with pytest.raises(ValueError, match="Unknown provider"):
        LLMProviderFactory.create("unknown_provider")


def test_factory_uses_env_var_provider(monkeypatch) -> None:
    """Factory should fall back to LLM_PROVIDER env var when no arg is passed."""
    _set_provider_env(monkeypatch, "openai")

    import unittest.mock as mock, sys
    fake_class = mock.MagicMock(__name__="ChatOpenAI")
    fake_instance = mock.MagicMock()
    fake_class.return_value = fake_instance

    with mock.patch.dict(sys.modules, {"langchain_openai": mock.MagicMock(ChatOpenAI=fake_class)}):
        from llm.provider_factory import LLMProviderFactory

        result = LLMProviderFactory.create()  # no explicit provider

    assert result is fake_instance


def test_factory_respects_temperature(monkeypatch) -> None:
    """LLM_TEMPERATURE env var should be passed to the provider constructor."""
    _set_provider_env(monkeypatch, "anthropic")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.7")

    import unittest.mock as mock, sys
    fake_class = mock.MagicMock(__name__="ChatAnthropic")
    fake_class.return_value = mock.MagicMock()

    with mock.patch.dict(sys.modules, {"langchain_anthropic": mock.MagicMock(ChatAnthropic=fake_class)}):
        from llm.provider_factory import LLMProviderFactory

        LLMProviderFactory.create("anthropic")

    call_kwargs = fake_class.call_args.kwargs
    assert call_kwargs.get("temperature") == pytest.approx(0.7)
