
import pytest

from hamilton_assistant.schemas import CityQuestion
from hamilton_assistant.structured import validate_with_repair


def test_valid_response_needs_no_repair():
    raw_response = """
    {
        "category": "waste_collection",
        "requires_official_source": true,
        "explanation": "The question concerns garbage collection."
    }
    """

    def repair(raw, error):
        raise AssertionError("Repair should not be called")

    result = validate_with_repair(
        raw_response,
        CityQuestion,
        repair,
    )

    assert result.category == "waste_collection"
    assert result.requires_official_source is True


def test_invalid_response_is_successfully_repaired():
    raw_response = """
    {
        "category": "healthcare",
        "requires_official_source": true,
        "explanation": "Invalid category."
    }
    """

    def repair(raw, error):
        assert raw == raw_response
        assert "category" in error

        return """
        {
            "category": "other",
            "requires_official_source": true,
            "explanation": "The question is outside the listed categories."
        }
        """

    result = validate_with_repair(
        raw_response,
        CityQuestion,
        repair,
    )

    assert result.category == "other"


def test_invalid_response_fails_after_one_repair():
    raw_response = '{"category": "healthcare"}'
    repair_calls = 0

    def repair(raw, error):
        nonlocal repair_calls
        repair_calls += 1

        return '{"category": "healthcare"}'

    with pytest.raises(
        ValueError,
        match="remained invalid after one repair attempt",
    ):
        validate_with_repair(
            raw_response,
            CityQuestion,
            repair,
        )

    assert repair_calls == 1


def test_invalid_json_can_be_repaired():
    raw_response = "This is not valid JSON"

    def repair(raw, error):
        return """
        {
            "category": "other",
            "requires_official_source": false,
            "explanation": "The response was corrected."
        }
        """

    result = validate_with_repair(
        raw_response,
        CityQuestion,
        repair,
    )

    assert result.category == "other"
    assert result.requires_official_source is False
