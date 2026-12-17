
from pydantic import BaseModel, ValidationError


def validate_with_repair(
    raw_response: str,
    schema: type[BaseModel],
    repair,
) -> BaseModel:
    """
    Validate model output against a Pydantic schema.

    If validation fails, ask the repair function once
    to produce corrected JSON.
    """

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
