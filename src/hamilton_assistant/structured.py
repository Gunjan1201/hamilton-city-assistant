
from pydantic import BaseModel, ValidationError


def validate_with_repair(
    raw_response: str,
    schema: type[BaseModel],
    repair,
) -> BaseModel:
    """Validate model output and allow one repair attempt."""

    try:
        return schema.model_validate_json(raw_response)

    except ValidationError as original_error:
        repaired_response = repair(
            raw_response,
            str(original_error),
        )

        try:
            return schema.model_validate_json(repaired_response)

        except ValidationError as repair_error:
            raise ValueError(
                "Structured output remained invalid after one repair attempt."
            ) from repair_error


def generate_structured(
    provider,
    messages: list[dict],
    schema: type[BaseModel],
) -> BaseModel:
    """
    Generate structured output through any compatible provider.

    The provider must implement generate(messages).
    """

    raw_response = provider.generate(messages)

    def repair(invalid_response: str, validation_error: str) -> str:
        repair_messages = messages + [
            {
                "role": "assistant",
                "content": invalid_response,
            },
            {
                "role": "user",
                "content": (
                    "Your previous response did not match the required "
                    "JSON schema. Correct it and return only valid JSON.\n\n"
                    f"Required schema:\n{schema.model_json_schema()}\n\n"
                    f"Validation errors:\n{validation_error}"
                ),
            },
        ]

        return provider.generate(repair_messages)

    return validate_with_repair(
        raw_response,
        schema,
        repair,
    )
