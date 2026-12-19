import pytest

from hamilton_assistant.prompts.registry import PromptRegistry


def test_loads_production_prompt():
    registry = PromptRegistry()

    prompt = registry.get_prompt(
        "production",
        city_name="Hamilton",
    )

    assert "Hamilton City Assistant" in prompt
    assert "official Hamilton sources" in prompt
    assert "Never invent" in prompt


def test_loads_development_prompt():
    registry = PromptRegistry()

    prompt = registry.get_prompt(
        "development",
        city_name="Hamilton",
    )

    assert "development mode" in prompt
    assert "Hamilton" in prompt


def test_replaces_template_variables():
    registry = PromptRegistry()

    prompt = registry.get_prompt(
        "production",
        city_name="Toronto",
    )

    assert "Toronto City Assistant" in prompt
    assert "{city_name}" not in prompt


def test_rejects_unsupported_environment():
    registry = PromptRegistry()

    with pytest.raises(ValueError):
        registry.get_prompt(
            "testing",
            city_name="Hamilton",
        )


def test_rejects_missing_template_variable():
    registry = PromptRegistry()

    with pytest.raises(ValueError, match="Missing prompt variable"):
        registry.get_prompt("production")


def test_rejects_missing_template_file(tmp_path):
    registry = PromptRegistry(templates_dir=tmp_path)

    with pytest.raises(FileNotFoundError):
        registry.get_prompt(
            "production",
            city_name="Hamilton",
        )
