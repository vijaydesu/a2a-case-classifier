"""Shared pytest fixtures and configuration."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def reset_settings_cache() -> None:
    """Reset the Settings singleton between tests so env patches take effect."""
    import schemas.config_schema as cfg_mod

    cfg_mod._settings_instance = None
    yield
    cfg_mod._settings_instance = None
