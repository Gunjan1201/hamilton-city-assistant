from pathlib import Path
from typing import Literal


PromptEnvironment = Literal["development", "production"]


class PromptRegistry:
    """Loads and renders environment-specific assistant prompts."""

    PROMPT_FILES = {
        "development": "city_assistant_dev.txt",
        "production": "city_assistant.txt",
    }

    def __init__(self, templates_dir: Path | None = None):
        self.templates_dir = (
            templates_dir
            if templates_dir is not None
            else Path(__file__).parent / "templates"
        )

    def get_prompt(
        self,
        environment: PromptEnvironment,
        **variables: str,
    ) -> str:
        if environment not in self.PROMPT_FILES:
            raise ValueError(
                f"Unsupported prompt environment: {environment}"
            )

        template_path = (
            self.templates_dir / self.PROMPT_FILES[environment]
        )

        if not template_path.is_file():
            raise FileNotFoundError(
                f"Prompt template not found: {template_path}"
            )

        template = template_path.read_text(encoding="utf-8")

        try:
            prompt = template.format(**variables)
        except KeyError as error:
            raise ValueError(
                f"Missing prompt variable: {error.args[0]}"
            ) from error

        return prompt.strip()