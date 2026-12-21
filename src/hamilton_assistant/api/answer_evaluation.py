from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass(frozen=True, slots=True)
class ExpectedClaim:
    """A manually reviewed factual point expected in an answer."""

    claim_id: str
    description: str
    supporting_source_urls: frozenset[str]

    def __post_init__(self) -> None:
        if not self.claim_id.strip():
            raise ValueError("Claim ID must not be empty.")

        if not self.description.strip():
            raise ValueError("Claim description must not be empty.")

        if not self.supporting_source_urls:
            raise ValueError("A claim must have at least one supporting source URL.")


@dataclass(frozen=True, slots=True)
class EvaluatedClaim:
    """Human-reviewed assessment of one factual claim in an answer."""

    claim_id: str
    supported: bool
    citation_labels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AnswerEvaluation:
    """Evaluation results for one generated answer."""

    groundedness: float
    citation_validity: float
    citation_coverage: float
    completeness: float
    abstention_correct: bool
    claim_count: int
    supported_claim_count: int
    valid_citation_count: int
    expected_claim_count: int
    covered_claim_count: int

    def __post_init__(self) -> None:
        metrics = (
            self.groundedness,
            self.citation_validity,
            self.citation_coverage,
            self.completeness,
        )

        if any(not 0.0 <= metric <= 1.0 for metric in metrics):
            raise ValueError("Evaluation metrics must be between 0 and 1.")

        counts = (
            self.claim_count,
            self.supported_claim_count,
            self.valid_citation_count,
            self.expected_claim_count,
            self.covered_claim_count,
        )

        if any(count < 0 for count in counts):
            raise ValueError("Evaluation counts must not be negative.")

        if self.supported_claim_count > self.claim_count:
            raise ValueError("Supported claims cannot exceed total claims.")

        if self.covered_claim_count > self.supported_claim_count:
            raise ValueError("Covered claims cannot exceed supported claims.")


@dataclass(frozen=True, slots=True)
class AnswerEvaluationSummary:
    """Average answer-quality metrics across evaluation cases."""

    case_count: int
    groundedness: float
    citation_validity: float
    citation_coverage: float
    completeness: float
    abstention_accuracy: float

    def __post_init__(self) -> None:
        if self.case_count <= 0:
            raise ValueError("Case count must be positive.")

        metrics = (
            self.groundedness,
            self.citation_validity,
            self.citation_coverage,
            self.completeness,
            self.abstention_accuracy,
        )

        if any(not 0.0 <= metric <= 1.0 for metric in metrics):
            raise ValueError("Summary metrics must be between 0 and 1.")


class AnswerEvaluator:
    """Evaluate manually annotated answers and their source citations."""

    @staticmethod
    def _is_official_url(url: str) -> bool:
        """Check that a citation points to the official Hamilton website."""

        parsed = urlparse(url)

        return (
            parsed.scheme == "https"
            and parsed.hostname is not None
            and (
                parsed.hostname == "hamilton.ca"
                or parsed.hostname.endswith(".hamilton.ca")
            )
        )

    @classmethod
    def evaluate(
        cls,
        evaluated_claims: Sequence[EvaluatedClaim],
        expected_claims: Sequence[ExpectedClaim],
        citations: Sequence[dict[str, str]],
        should_abstain: bool,
        abstained: bool,
    ) -> AnswerEvaluation:
        """Calculate deterministic metrics from reviewed evaluation data."""

        expected_by_id = {claim.claim_id: claim for claim in expected_claims}

        if len(expected_by_id) != len(expected_claims):
            raise ValueError("Expected claim IDs must be unique.")

        evaluated_ids = [claim.claim_id for claim in evaluated_claims]

        if len(set(evaluated_ids)) != len(evaluated_ids):
            raise ValueError("Evaluated claim IDs must be unique.")

        unknown_ids = set(evaluated_ids) - set(expected_by_id)

        if unknown_ids:
            raise ValueError(
                f"Evaluated claims contain unknown IDs: {sorted(unknown_ids)}"
            )

        citation_by_label: dict[str, dict[str, str]] = {}

        for citation in citations:
            label = citation.get("label", "").strip()

            if not label:
                raise ValueError("Citation labels must not be empty.")

            if label in citation_by_label:
                raise ValueError(f"Duplicate citation label: {label}")

            citation_by_label[label] = citation

        claim_count = len(evaluated_claims)
        expected_count = len(expected_claims)

        supported_count = sum(claim.supported for claim in evaluated_claims)

        covered_ids = {
            claim.claim_id
            for claim in evaluated_claims
            if (
                claim.supported
                and any(
                    citation_by_label.get(label, {}).get("url")
                    in expected_by_id[claim.claim_id].supporting_source_urls
                    and cls._is_official_url(
                        citation_by_label.get(label, {}).get("url", "")
                    )
                    for label in claim.citation_labels
                )
            )
        }

        valid_citation_count = sum(
            cls._is_official_url(citation.get("url", "")) for citation in citations
        )

        total_citation_count = len(citations)

        groundedness = supported_count / claim_count if claim_count else 1.0

        citation_validity = (
            valid_citation_count / total_citation_count
            if total_citation_count
            else (1.0 if not evaluated_claims else 0.0)
        )

        citation_coverage = (
            len(covered_ids) / supported_count if supported_count else 1.0
        )

        # Completeness measures supported expected claims present in
        # the answer. It does not depend on whether citations were supplied.
        completeness = supported_count / expected_count if expected_count else 1.0

        return AnswerEvaluation(
            groundedness=groundedness,
            citation_validity=citation_validity,
            citation_coverage=citation_coverage,
            completeness=completeness,
            abstention_correct=should_abstain == abstained,
            claim_count=claim_count,
            supported_claim_count=supported_count,
            valid_citation_count=valid_citation_count,
            expected_claim_count=expected_count,
            covered_claim_count=len(covered_ids),
        )

    @staticmethod
    def summarize(
        evaluations: Sequence[AnswerEvaluation],
    ) -> AnswerEvaluationSummary:
        """Calculate average metrics across answer evaluations."""

        if not evaluations:
            raise ValueError("At least one evaluation is required.")

        count = len(evaluations)

        return AnswerEvaluationSummary(
            case_count=count,
            groundedness=sum(item.groundedness for item in evaluations) / count,
            citation_validity=sum(item.citation_validity for item in evaluations)
            / count,
            citation_coverage=sum(item.citation_coverage for item in evaluations)
            / count,
            completeness=sum(item.completeness for item in evaluations) / count,
            abstention_accuracy=sum(item.abstention_correct for item in evaluations)
            / count,
        )
