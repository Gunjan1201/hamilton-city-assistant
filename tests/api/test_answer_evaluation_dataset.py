import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvaluationClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    supporting_source_urls: list[str] = Field(min_length=1)


class EvaluationClaimAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1)
    supported: bool
    citation_labels: list[str] = Field(default_factory=list)


class EvaluationCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    category: str = Field(min_length=1)


class AnswerEvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    should_abstain: bool
    reference_abstained: bool
    expected_claims: list[EvaluationClaim]
    reference_answer: str = Field(min_length=1)
    reference_claim_annotations: list[EvaluationClaimAnnotation]
    reference_citations: list[EvaluationCitation]
    evidence_chunk_ids: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_claim_references(self):
        expected_ids = {claim.claim_id for claim in self.expected_claims}
        annotation_ids = [
            annotation.claim_id for annotation in self.reference_claim_annotations
        ]

        if len(expected_ids) != len(self.expected_claims):
            raise ValueError("Expected claim IDs must be unique.")

        if len(annotation_ids) != len(set(annotation_ids)):
            raise ValueError("Annotation claim IDs must be unique.")

        if set(annotation_ids) != expected_ids:
            raise ValueError("Reference annotations must match expected claim IDs.")

        citation_labels = {citation.label for citation in self.reference_citations}

        annotation_labels = {
            label
            for annotation in self.reference_claim_annotations
            for label in annotation.citation_labels
        }

        if len(citation_labels) != len(self.reference_citations):
            raise ValueError("Reference citation labels must be unique.")

        if not annotation_labels.issubset(citation_labels):
            raise ValueError(
                "Every annotation citation label must exist in reference citations."
            )

        if self.should_abstain and any(
            annotation.supported for annotation in self.reference_claim_annotations
        ):
            raise ValueError("Abstention cases cannot contain supported claims.")

        if self.reference_abstained and self.reference_claim_annotations:
            raise ValueError(
                "Abstained reference answers cannot contain factual claim annotations."
            )

        return self


def load_evaluation_cases(
    path: Path | str,
) -> list[AnswerEvaluationCase]:
    dataset_path = Path(path)

    with dataset_path.open("r", encoding="utf-8") as file:
        raw_cases = json.load(file)

    if not isinstance(raw_cases, list):
        raise TypeError("Evaluation dataset must contain a JSON list.")

    cases = [AnswerEvaluationCase.model_validate(case) for case in raw_cases]

    case_ids = [case.id for case in cases]

    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Evaluation case IDs must be unique.")

    return cases
