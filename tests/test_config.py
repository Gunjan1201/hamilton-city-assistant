
import pytest

from hamilton_assistant.config import get_model_config


def test_openai_config():
    config = get_model_config("openai")

    assert config.provider == "openai"
    assert config.model == "gpt-6-luna"
    assert config.max_output_tokens == 500


def test_cheap_config():
    config = get_model_config("cheap")

    assert config.provider == "cheap"
    assert config.max_output_tokens == 250


def test_local_config():
    config = get_model_config("local")

    assert config.provider == "local"
    assert config.model == "simulated-local-model"


def test_unsupported_provider():
    with pytest.raises(ValueError, match="Unsupported provider"):
        get_model_config("unknown")
