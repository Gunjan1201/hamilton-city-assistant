
import argparse
import json
import os
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from hamilton_assistant.config import get_model_config
from hamilton_assistant.providers import OpenAIProvider

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

DEFAULT_PREPARATION_FILE = (
    EVALUATION_DIR
    / "answer_comparison_preparation_20261222T011008Z.json"
)

EXPECTED_CASE_IDS = {
    "water_billing_transition",
    "recreation_assistance",
    "social_housing_waitlist",
    "building_permit_requirements",
}

MAX_OUTPUT_TOKENS_PER_ANSWER = 500
MAX_TOTAL_OUTPUT_TOKENS = 4000


def load_preparation(path: Path) -> dict:
    """Load and validate the prepared comparison."""

    if not path.is_file():
        raise FileNotFoundError(f"Preparation report not found: {path}")

    report = json.loads(path.read_text(encoding="utf-8-sig"))

    if report.get("generation_performed") is not False:
        raise ValueError("Expected a preparation-only report.")

    if report.get("case_count") != 4:
        raise ValueError("Expected exactly four benchmark cases.")

    cases = report.get("cases", [])
    found_ids = {case["id"] for case in cases}

    if found_ids != EXPECTED_CASE_IDS:
        raise ValueError(
            f"Unexpected case IDs. Found: {sorted(found_ids)}"
        )

    for case in cases:
        for method in ("flat", "hierarchical"):
            prepared = case.get(method)

            if not prepared or not prepared.get("messages"):
                raise ValueError(
                    f"Missing {method} messages for {case['id']}."
                )

            if not prepared.get("citations_available"):
                raise ValueError(
                    f"Missing {method} citations for {case['id']}."
                )

    return report


def create_usage_callback():
    """Collect actual token usage reported by the API."""

    records = []

    def callback(usage):
        records.append(
            {
                "model": usage.model,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "estimated_cost_usd": (
                    str(usage.estimated_cost_usd)
                    if usage.estimated_cost_usd is not None
                    else None
                ),
            }
        )

    return callback, records


def generate_one(
    provider: OpenAIProvider,
    case: dict,
    method: str,
) -> dict:
    """Generate one answer and preserve its available citations."""

    prepared = case[method]
    callback, usage_records = create_usage_callback()

    messages = prepared["messages"]

    started_at = datetime.now(UTC).isoformat()

    answer = provider.generate(
        messages,
        usage_callback=callback,
    )

    completed_at = datetime.now(UTC).isoformat()

    citations = prepared["citations_available"]

    # Keep only sources explicitly cited in the generated answer.
    from hamilton_assistant.api.answer_generation import (
        select_cited_sources,
    )

    selected_citations = select_cited_sources(
        answer,
        citations,
    )

    if usage_records:
        usage = usage_records[-1]
    else:
        usage = {
            "model": provider.model,
            "input_tokens": None,
            "output_tokens": None,
            "estimated_cost_usd": None,
        }

    return {
        "case_id": case["id"],
        "query": case["query"],
        "method": method,
        "generated_at": completed_at,
        "started_at": started_at,
        "answer": answer,
        "available_citations": citations,
        "selected_citations": selected_citations,
        "usage": usage,
        "usage_reported": bool(usage_records),
    }


def save_report(path: Path, report: dict) -> None:
    """Atomically save the latest comparison results."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate flat versus hierarchical answer comparisons."
    )

    parser.add_argument(
        "--preparation",
        type=Path,
        default=DEFAULT_PREPARATION_FILE,
        help="Preparation JSON file.",
    )

    parser.add_argument(
        "--confirm-live-generation",
        action="store_true",
        help="Authorize eight live answer-generation requests.",
    )

    args = parser.parse_args()

    if not args.confirm_live_generation:
        parser.error(
            "Pass --confirm-live-generation to authorize live generation."
        )

    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    preparation = load_preparation(args.preparation)

    provider_name = os.getenv("HAMILTON_MODEL_PROVIDER", "openai")
    model_config = get_model_config(provider_name)

    if model_config.provider != "openai":
        raise RuntimeError(
            "This comparison requires HAMILTON_MODEL_PROVIDER=openai."
        )

    if model_config.max_output_tokens != MAX_OUTPUT_TOKENS_PER_ANSWER:
        raise RuntimeError(
            "Expected 500 output tokens per answer. "
            f"Configured: {model_config.max_output_tokens}."
        )

    if preparation.get("answer_model") != model_config.model:
        raise RuntimeError(
            "Preparation and current model configurations do not match."
        )

    estimated_output = (
        len(EXPECTED_CASE_IDS)
        * 2
        * MAX_OUTPUT_TOKENS_PER_ANSWER
    )

    if estimated_output != MAX_TOTAL_OUTPUT_TOKENS:
        raise RuntimeError("Unexpected maximum output token calculation.")

    client = OpenAI()

    provider = OpenAIProvider(
        client=client,
        model=model_config.model,
        max_output_tokens=MAX_OUTPUT_TOKENS_PER_ANSWER,
        max_attempts=1,
    )

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    output_path = (
        EVALUATION_DIR
        / f"answer_comparison_results_{timestamp}.json"
    )

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "stage": "answer_generation",
        "generation_complete": False,
        "model": model_config.model,
        "max_output_tokens_per_answer": MAX_OUTPUT_TOKENS_PER_ANSWER,
        "expected_answer_count": 8,
        "preparation_file": str(args.preparation),
        "results": [],
        "failures": [],
        "actual_usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": "0",
        },
    }

    save_report(output_path, report)

    print("\n===== ANSWER GENERATION =====")
    print(f"Model: {model_config.model}")
    print("Questions: 4")
    print("Methods: flat and hierarchical")
    print("Maximum output tokens per answer: 500")
    print("Maximum total output tokens: 4,000")
    print("Results are saved after every successful answer.")
    print(f"Output: {output_path}")

    # Generate one method at a time for each question.
    for case in preparation["cases"]:
        for method in ("flat", "hierarchical"):
            label = f"{case['id']} / {method}"

            print(f"\nGenerating: {label}")

            try:
                result = generate_one(
                    provider=provider,
                    case=case,
                    method=method,
                )

                report["results"].append(result)

                usage = result["usage"]

                if usage["input_tokens"] is not None:
                    report["actual_usage"]["input_tokens"] += (
                        usage["input_tokens"]
                    )

                if usage["output_tokens"] is not None:
                    report["actual_usage"]["output_tokens"] += (
                        usage["output_tokens"]
                    )

                if usage["estimated_cost_usd"] is not None:
                    current_cost = Decimal(
                        report["actual_usage"]["estimated_cost_usd"]
                    )

                    report["actual_usage"]["estimated_cost_usd"] = str(
                        current_cost
                        + Decimal(usage["estimated_cost_usd"])
                    )

                save_report(output_path, report)

                print(
                    "  Answer saved. "
                    f"Input tokens: {usage['input_tokens']}, "
                    f"Output tokens: {usage['output_tokens']}, "
                    f"Cost: ${usage['estimated_cost_usd']}"
                )

            except Exception as error:  # noqa: BLE001
                # Record any failure and stop to avoid further API requests.
                report["failures"].append(
                    {
                        "case_id": case["id"],
                        "method": method,
                        "error": str(error),
                        "failed_at": datetime.now(UTC).isoformat(),
                    }
                )

                save_report(output_path, report)

                print(f"  FAILED: {error}")
                print("  Stopping to avoid further API requests.")
                break

        if report["failures"]:
            break

    report["generation_complete"] = (
        len(report["results"]) == 8
        and not report["failures"]
    )

    report["completed_at"] = datetime.now(UTC).isoformat()

    save_report(output_path, report)

    print("\n===== GENERATION SUMMARY =====")
    print(f"Answers generated: {len(report['results'])}/8")
    print(f"Failures: {len(report['failures'])}")
    print(
        "Actual input tokens: "
        f"{report['actual_usage']['input_tokens']}"
    )
    print(
        "Actual output tokens: "
        f"{report['actual_usage']['output_tokens']}"
    )
    print(
        "Estimated API cost: "
        f"${report['actual_usage']['estimated_cost_usd']} USD"
    )
    print(f"Complete: {report['generation_complete']}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
