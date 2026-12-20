from dataclasses import dataclass
from pathlib import Path

from hamilton_assistant.api.answer_evaluation import (
    AnswerEvaluation,
    AnswerEvaluationSummary,
    AnswerEvaluator,
    EvaluatedClaim,
    ExpectedClaim,
)
from hamilton_assistant.api.generated_answer_review import (
    GeneratedAnswerReviewCase,
    load_generated_answer_reviews,
)


@dataclass(frozen=True, slots=True)
class GeneratedAnswerEvaluation:
    """Evaluation results for one independently reviewed generated answer."""

    case_id: str
    evaluation: AnswerEvaluation
    irrelevant_citation_count: int
    total_citation_count: int


def evaluate_generated_review(
    review: GeneratedAnswerReviewCase,
) -> GeneratedAnswerEvaluation:
    """Evaluate one generated answer using its human-reviewed annotations."""

    expected_claims = [
        ExpectedClaim(
            claim_id=claim.claim_id,
            description=claim.description,
            supporting_source_urls=frozenset(claim.supporting_source_urls),
        )
        for claim in review.expected_claims
    ]

    evaluated_claims = [
        EvaluatedClaim(
            claim_id=annotation.claim_id,
            supported=annotation.supported,
            citation_labels=tuple(annotation.citation_labels),
        )
        for annotation in review.reviewed_claim_annotations
    ]

    citations = [citation.model_dump() for citation in review.generated_citations]

    evaluation = AnswerEvaluator.evaluate(
        evaluated_claims=evaluated_claims,
        expected_claims=expected_claims,
        citations=citations,
        should_abstain=review.should_abstain,
        abstained=review.reviewed_abstained,
    )

    expected_by_id = {claim.claim_id: claim for claim in expected_claims}

    citation_by_label = {citation["label"]: citation for citation in citations}

    relevant_labels: set[str] = set()

    for annotation in evaluated_claims:
        if not annotation.supported:
            continue

        expected_claim = expected_by_id[annotation.claim_id]

        for label in annotation.citation_labels:
            citation = citation_by_label.get(label)

            if citation is None:
                continue

            url = citation.get("url", "")

            if (
                url in expected_claim.supporting_source_urls
                and AnswerEvaluator._is_official_url(url)
            ):
                relevant_labels.add(label)

    irrelevant_citation_count = sum(
        citation["label"] not in relevant_labels for citation in citations
    )

    return GeneratedAnswerEvaluation(
        case_id=review.case_id,
        evaluation=evaluation,
        irrelevant_citation_count=irrelevant_citation_count,
        total_citation_count=len(citations),
    )


def evaluate_generated_review_dataset(
    path: Path | str,
) -> tuple[
    list[GeneratedAnswerEvaluation],
    AnswerEvaluationSummary,
]:
    """Evaluate all independently reviewed generated answers."""

    reviews = load_generated_answer_reviews(path)

    if not reviews:
        raise ValueError("Generated-answer review dataset contains no cases.")

    results = [evaluate_generated_review(review) for review in reviews]

    summary = AnswerEvaluator.summarize([result.evaluation for result in results])

    return results, summary


def print_generated_answer_evaluation_report(
    results: list[GeneratedAnswerEvaluation],
    summary: AnswerEvaluationSummary,
) -> None:
    """Print generated-answer metrics and citation relevance results."""

    print("\nGENERATED ANSWER EVALUATION")
    print("=" * 65)

    for result in results:
        evaluation = result.evaluation

        print(f"\nCase: {result.case_id}")
        print(f"  Groundedness:          {evaluation.groundedness:.3f}")
        print(f"  Citation validity:     {evaluation.citation_validity:.3f}")
        print(f"  Citation coverage:     {evaluation.citation_coverage:.3f}")
        print(f"  Completeness:          {evaluation.completeness:.3f}")
        print(f"  Abstention correct:    {evaluation.abstention_correct}")
        print(
            f"  Irrelevant citations:  "
            f"{result.irrelevant_citation_count}/{result.total_citation_count}"
        )
        print(
            f"  Supported claims:     "
            f"{evaluation.supported_claim_count}/"
            f"{evaluation.claim_count}"
        )
        print(
            f"  Covered claims:       "
            f"{evaluation.covered_claim_count}/"
            f"{evaluation.supported_claim_count}"
        )

    total_irrelevant = sum(result.irrelevant_citation_count for result in results)
    total_citations = sum(result.total_citation_count for result in results)

    print("\nAGGREGATE RESULTS")
    print("=" * 65)
    print(f"Cases evaluated:        {summary.case_count}")
    print(f"Groundedness:           {summary.groundedness:.3f}")
    print(f"Citation validity:      {summary.citation_validity:.3f}")
    print(f"Citation coverage:      {summary.citation_coverage:.3f}")
    print(f"Completeness:           {summary.completeness:.3f}")
    print(f"Abstention accuracy:    {summary.abstention_accuracy:.3f}")
    print(f"Irrelevant citations:   {total_irrelevant}/{total_citations}")
