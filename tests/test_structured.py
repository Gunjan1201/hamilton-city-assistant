
import pytest
from pydantic import BaseModel

from hamilton_assistant.structured import generate_structured


class CityAnswer(BaseModel):
    category: str
    answer: str


class FakeProvider:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)

        if not self.responses:
            raise RuntimeError("No fake responses remaining")

        return self.responses.pop(0)


def test_generate_structured_returns_valid_response_without_repair():
    provider = FakeProvider(
        [
            '{"category": "waste_collection", "answer": "Check the city website."}'
        ]
    )

    result = generate_structured(
        provider,
        [{"role": "user", "content": "When is garbage collection?"}],
        CityAnswer,
    )

    assert isinstance(result, CityAnswer)
    assert result.category == "waste_collection"
    assert len(provider.calls) == 1


def test_generate_structured_repairs_invalid_response_once():
    provider = FakeProvider(
        [
            '{"category": "waste_collection"}',
            '{"category": "waste_collection", "answer": "Check the city website."}',
        ]
    )

    result = generate_structured(
        provider,
        [{"role": "user", "content": "When is garbage collection?"}],
        CityAnswer,
    )

    assert isinstance(result, CityAnswer)
    assert result.answer == "Check the city website."
    assert len(provider.calls) == 2


def test_generate_structured_fails_after_one_invalid_repair():
    provider = FakeProvider(
        [
            '{"category": "waste_collection"}',
            '{"category": "waste_collection"}',
        ]
    )

    with pytest.raises(
        ValueError,
        match="remained invalid after one repair attempt",
    ):
        generate_structured(
            provider,
            [{"role": "user", "content": "When is garbage collection?"}],
            CityAnswer,
        )

    assert len(provider.calls) == 2
