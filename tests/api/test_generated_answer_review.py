import json

import pytest
from pydantic import ValidationError

from hamilton_assistant.api.generated_answer_review import (
    GeneratedAnswerReviewCase,
    load_generated_answer_reviews,
)


def create_review_data() -> dict:
    return {
        "case_id": "recycling_contact",
        "query": "Who should I contact if my recycling was not collected?",
        "generated_answer": "Contact GFL Environmental at 1-844-620-4351.",
        "generated_status": "completed",
        "generated_abstained": False,
        "reviewed_abstained": False,
        "should_abstain": False,
        "expected_claims": [
            {
                "claim_id": "gfl_contact",
                "description": "Residents should contact GFL Environmental.",
                "supporting_source_urls": [
                    "https://www.hamilton.ca/home-neighbourhood/garbage-recycling/blue-box-recycling"
                ],
            }
        ],
        "reviewed_claim_annotations": [
            {
                "claim_id": "gfl_contact",
                "supported": True,
                "citation_labels": ["S1"],
            }
        ],
        "generated_citations": [
            {
                "label": "S1",
                "title": "Blue Box & Recycling",
                "url": "https://www.hamilton.ca/home-neighbourhood/garbage-recycling/blue-box-recycling",
                "category": "waste_recycling",
            }
        ],
    }


def test_generated_answer_review_accepts_valid_data():
    review = GeneratedAnswerReviewCase.model_validate(create_review_data())

    assert review.case_id == "recycling_contact"
    assert review.reviewed_claim_annotations[0].supported is True
    assert review.reviewed_abstained is False


def test_reviewed_abstention_can_differ_from_generated_abstention():
    data = create_review_data()
    data["generated_abstained"] = False
    data["reviewed_abstained"] = True
    data["expected_claims"] = []
    data["reviewed_claim_annotations"] = []
    data["generated_citations"] = []

    review = GeneratedAnswerReviewCase.model_validate(data)

    assert review.generated_abstained is False
    assert review.reviewed_abstained is True


def test_generated_answer_review_rejects_duplicate_expected_claim_ids():
    data = create_review_data()
    data["expected_claims"].append(data["expected_claims"][0])

    with pytest.raises(ValidationError, match="Expected claim IDs must be unique"):
        GeneratedAnswerReviewCase.model_validate(data)


def test_generated_answer_review_rejects_duplicate_annotation_ids():
    data = create_review_data()
    data["reviewed_claim_annotations"].append(data["reviewed_claim_annotations"][0])

    with pytest.raises(ValidationError, match="Reviewed claim IDs must be unique"):
        GeneratedAnswerReviewCase.model_validate(data)


def test_generated_answer_review_requires_annotations_for_all_claims():
    data = create_review_data()
    data["reviewed_claim_annotations"] = []

    with pytest.raises(
        ValidationError,
        match="Reviewed annotations must match expected claim IDs",
    ):
        GeneratedAnswerReviewCase.model_validate(data)


def test_generated_answer_review_rejects_unknown_citation_labels():
    data = create_review_data()
    data["reviewed_claim_annotations"][0]["citation_labels"] = ["S9"]

    with pytest.raises(
        ValidationError,
        match="Every reviewed citation label must exist",
    ):
        GeneratedAnswerReviewCase.model_validate(data)


def test_generated_answer_review_rejects_duplicate_citation_labels():
    data = create_review_data()
    data["generated_citations"].append(data["generated_citations"][0])

    with pytest.raises(
        ValidationError,
        match="Generated citation labels must be unique",
    ):
        GeneratedAnswerReviewCase.model_validate(data)


def test_formally_abstained_answer_cannot_have_supported_claims():
    data = create_review_data()
    data["generated_abstained"] = True

    with pytest.raises(
        ValidationError,
        match="Formally abstained answers cannot contain supported claims",
    ):
        GeneratedAnswerReviewCase.model_validate(data)


def test_reviewed_abstention_cannot_have_supported_claims():
    data = create_review_data()
    data["reviewed_abstained"] = True

    with pytest.raises(
        ValidationError,
        match="Reviewed abstentions cannot contain supported claims",
    ):
        GeneratedAnswerReviewCase.model_validate(data)


def test_expected_abstention_cannot_have_supported_claims():
    data = create_review_data()
    data["should_abstain"] = True

    with pytest.raises(
        ValidationError,
        match="Expected-abstention cases cannot contain supported claims",
    ):
        GeneratedAnswerReviewCase.model_validate(data)


def test_load_generated_answer_reviews(tmp_path):
    review_path = tmp_path / "generated_answer_reviews.json"
    review_path.write_text(
        json.dumps([create_review_data()]),
        encoding="utf-8",
    )

    reviews = load_generated_answer_reviews(review_path)

    assert len(reviews) == 1
    assert reviews[0].case_id == "recycling_contact"


def test_loader_rejects_duplicate_case_ids(tmp_path):
    review_path = tmp_path / "generated_answer_reviews.json"
    data = create_review_data()

    review_path.write_text(
        json.dumps([data, data]),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Generated-answer review case IDs must be unique",
    ):
        load_generated_answer_reviews(review_path)
