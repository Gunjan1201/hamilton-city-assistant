import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from hamilton_assistant.api.answer_evaluation_dataset import (
    AnswerEvaluationCase,
    load_evaluation_cases,
)
from hamilton_assistant.api.answer_generation import NO_EVIDENCE_RESPONSE


class GeneratedAnswerResult(BaseModel):
    """Actual output produced by ChatService for one evaluation question."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    answer: str
    citations: list[dict[str, Any]]
    status: str = Field(min_length=1)
    abstained: bool
    generated_at: datetime


class EndToEndEvaluationRun(BaseModel):
    """Collection of generated answers from one evaluation run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1)
    generated_at: datetime
    case_count: int = Field(ge=1)
    results: list[GeneratedAnswerResult]


def generate_case_answer(
    case: AnswerEvaluationCase,
    chat_service: Any,
) -> GeneratedAnswerResult:
    """Run one benchmark question through the ChatService."""

    response = chat_service.reply(case.query)

    answer = response.get("answer")
    citations = response.get("sources")
    status = response.get("status")

    if not isinstance(answer, str):
        raise TypeError(f"Case {case.id} returned an invalid answer.")

    if not isinstance(citations, list):
        raise TypeError(f"Case {case.id} returned invalid citations.")

    if not isinstance(status, str) or not status:
        raise ValueError(f"Case {case.id} returned an invalid status.")

    return GeneratedAnswerResult(
        case_id=case.id,
        query=case.query,
        answer=answer,
        citations=citations,
        status=status,
        abstained=answer.strip() == NO_EVIDENCE_RESPONSE,
        generated_at=datetime.now(UTC),
    )


def run_end_to_end_evaluation(
    dataset_path: Path | str,
    chat_service: Any,
) -> EndToEndEvaluationRun:
    """Generate actual answers for every case using an injected ChatService."""

    cases = load_evaluation_cases(dataset_path)

    if not cases:
        raise ValueError("Evaluation dataset contains no cases.")

    generated_at = datetime.now(UTC)
    results = [generate_case_answer(case, chat_service) for case in cases]

    return EndToEndEvaluationRun(
        run_id=generated_at.strftime("%Y%m%dT%H%M%S%fZ"),
        generated_at=generated_at,
        case_count=len(results),
        results=results,
    )


def save_evaluation_run(
    run: EndToEndEvaluationRun,
    output_path: Path | str,
) -> Path:
    """Save generated answers without modifying the reference dataset."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    destination.write_text(
        json.dumps(run.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return destination


def print_end_to_end_report(run: EndToEndEvaluationRun) -> None:
    """Print generated answers and their citations for manual review."""

    print("\nEND-TO-END ANSWER EVALUATION")
    print("=" * 70)
    print(f"Run ID: {run.run_id}")
    print(f"Generated: {run.generated_at.isoformat()}")
    print(f"Cases evaluated: {run.case_count}")

    for result in run.results:
        print("\n" + "-" * 70)
        print(f"Case: {result.case_id}")
        print(f"Question: {result.query}")
        print(f"Status: {result.status}")
        print(f"Abstained: {result.abstained}")

        print("\nGenerated answer:")
        print(result.answer)

        print("\nCitations:")
        if result.citations:
            for citation in result.citations:
                print(
                    f"  [{citation.get('label', 'N/A')}] "
                    f"{citation.get('title', 'Untitled')}"
                )
                print(f"      {citation.get('url', 'No URL')}")
        else:
            print("  No citations returned.")

    print("\n" + "=" * 70)
    print("Claim-level factual accuracy requires manual review.")
