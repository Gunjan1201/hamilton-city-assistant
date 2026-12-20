import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hamilton_assistant.api.answer_evaluation_dataset import (
    EvaluationCitation,
    EvaluationClaim,
    EvaluationClaimAnnotation,
)


class GeneratedAnswerReviewCase(BaseModel):
    """A generated answer and its independent human-review annotations."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    generated_answer: str
    generated_status: str = Field(min_length=1)
    generated_abstained: bool
    reviewed_abstained: bool
    should_abstain: bool
    expected_claims: list[EvaluationClaim]
    reviewed_claim_annotations: list[EvaluationClaimAnnotation]
    generated_citations: list[EvaluationCitation]

    @model_validator(mode="after")
    def validate_review(self):
        expected_ids = {claim.claim_id for claim in self.expected_claims}
        annotation_ids = [
            annotation.claim_id for annotation in self.reviewed_claim_annotations
        ]

        if len(expected_ids) != len(self.expected_claims):
            raise ValueError("Expected claim IDs must be unique.")

        if len(annotation_ids) != len(set(annotation_ids)):
            raise ValueError("Reviewed claim IDs must be unique.")

        if set(annotation_ids) != expected_ids:
            raise ValueError("Reviewed annotations must match expected claim IDs.")

        citation_labels = {citation.label for citation in self.generated_citations}

        if len(citation_labels) != len(self.generated_citations):
            raise ValueError("Generated citation labels must be unique.")

        annotation_labels = {
            label
            for annotation in self.reviewed_claim_annotations
            for label in annotation.citation_labels
        }

        if not annotation_labels.issubset(citation_labels):
            raise ValueError(
                "Every reviewed citation label must exist in generated citations."
            )

        if self.generated_abstained and any(
            annotation.supported for annotation in self.reviewed_claim_annotations
        ):
            raise ValueError(
                "Formally abstained answers cannot contain supported claims."
            )

        if self.reviewed_abstained and any(
            annotation.supported for annotation in self.reviewed_claim_annotations
        ):
            raise ValueError("Reviewed abstentions cannot contain supported claims.")

        if self.should_abstain and any(
            annotation.supported for annotation in self.reviewed_claim_annotations
        ):
            raise ValueError(
                "Expected-abstention cases cannot contain supported claims."
            )

        return self


def load_generated_answer_reviews(
    path: Path | str,
) -> list[GeneratedAnswerReviewCase]:
    """Load and validate independently reviewed generated answers."""

    review_path = Path(path)

    with review_path.open("r", encoding="utf-8") as file:
        raw_reviews = json.load(file)

    if not isinstance(raw_reviews, list):
        raise TypeError("Generated-answer reviews must be a JSON list.")

    reviews = [GeneratedAnswerReviewCase.model_validate(item) for item in raw_reviews]

    case_ids = [review.case_id for review in reviews]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Generated-answer review case IDs must be unique.")

    return reviews
