
from dataclasses import dataclass
from typing import Literal


ProviderName = Literal["openai", "cheap", "local"]


@dataclass(frozen=True)
class ModelConfig:
    provider: ProviderName
    model: str
    temperature: float = 0.2
    max_output_tokens: int = 500


MODEL_CONFIGS = {
    "openai": ModelConfig(
        provider="openai",
        model="gpt-6-luna",
    ),
    "cheap": ModelConfig(
        provider="cheap",
        model="gpt-6-luna",
        max_output_tokens=250,
    ),
    "local": ModelConfig(
        provider="local",
        model="simulated-local-model",
        max_output_tokens=250,
    ),
}


def get_model_config(provider: ProviderName) -> ModelConfig:
    try:
        return MODEL_CONFIGS[provider]
    except KeyError:
        raise ValueError(f"Unsupported provider: {provider}") from None
