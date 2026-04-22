"""Custom exception hierarchy for the A2A case classification system."""

from __future__ import annotations

__all__ = [
    "ClassificationSystemError",
    "ConfigurationError",
    "SalesforceAPIError",
    "TokenRefreshError",
    "ClassificationError",
    "ValidationError",
    "EscalationError",
]


class ClassificationSystemError(Exception):
    """Base exception for all classification system errors."""


class ConfigurationError(ClassificationSystemError):
    """Raised when required configuration env vars are absent or invalid."""

    def __init__(self, missing_vars: list[str], provider: str) -> None:
        self.missing_vars = missing_vars
        self.provider = provider
        vars_str = ", ".join(missing_vars)
        super().__init__(
            f"Provider '{provider}' requires the following env vars that are not set: {vars_str}"
        )


class SalesforceAPIError(ClassificationSystemError):
    """Raised when a Salesforce REST/GraphQL API call returns an error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(f"Salesforce API error (HTTP {status_code}): {message}")


class TokenRefreshError(SalesforceAPIError):
    """Raised when the OAuth 2.0 Client Credentials token refresh flow fails."""


class ClassificationError(ClassificationSystemError):
    """Raised when the classification pipeline encounters a fatal error."""


class ValidationError(ClassificationSystemError):
    """Raised when result validation fails inside the validator agent."""


class EscalationError(ClassificationSystemError):
    """Raised when escalation processing cannot proceed."""
