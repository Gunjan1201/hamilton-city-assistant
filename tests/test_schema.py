
import pytest
from pydantic import ValidationError

from hamilton_assistant.schemas import CityQuestion


def test_valid_city_question():
    question = CityQuestion(
        category="waste_collection",
        requires_official_source=True,
        explanation="The question concerns municipal waste collection.",
    )

    assert question.category == "waste_collection"
    assert question.requires_official_source is True


def test_invalid_category():
    with pytest.raises(ValidationError):
        CityQuestion(
            category="healthcare",
            requires_official_source=True,
            explanation="Testing an invalid category.",
        )


def test_invalid_boolean():
    with pytest.raises(ValidationError):
        CityQuestion(
            category="waste_collection",
            requires_official_source="yes",
            explanation="Testing an invalid boolean.",
        )
