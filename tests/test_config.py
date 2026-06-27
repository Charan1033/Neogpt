"""Tests for configuration module."""

import pytest
from config.settings import (
    Settings,
    AppConfig,
    DatabaseConfig,
    SearchConfig,
)


def test_app_config_defaults():
    """Test default app configuration."""
    config = AppConfig()
    assert config.name == "NeoGPT"
    assert config.version == "1.0.0"
    assert config.port == 8000


def test_database_config_defaults():
    """Test default database configuration."""
    config = DatabaseConfig()
    assert config.type == "sqlite"
    assert config.path == "./data/neogpt.db"


def test_search_config_defaults():
    """Test default search configuration."""
    config = SearchConfig()
    assert config.provider == "google"
    assert config.num_results == 10
    assert config.safe_search is True


def test_settings_from_env():
    """Test loading settings from environment variables."""
    settings = Settings.from_env()
    assert settings.app.name == "NeoGPT"
    assert settings.auth.secret_key is not None


def test_settings_validation():
    """Test settings validation."""
    settings = Settings()
    assert settings.app.debug is False
    assert settings.rate_limit.enabled is True
