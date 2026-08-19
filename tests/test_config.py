import pytest

from src.config import Config, ConfigError


def test_config_missing_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        Config.load()


def test_config_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("ESCALATION_CONFIDENCE_THRESHOLD", raising=False)
    config = Config.load()
    assert config.escalation_threshold == 0.35
    assert config.embedding_model == "text-embedding-3-small"


def test_config_bad_threshold(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ESCALATION_CONFIDENCE_THRESHOLD", "not-a-number")
    with pytest.raises(ConfigError):
        Config.load()
