
import logging
from dataclasses import dataclass
from decimal import Decimal
from time import perf_counter
from typing import ClassVar, Literal

from pydantic import BaseModel, Field

from hamilton_assistant.pricing import calculate_cost

logger = logging.getLogger(__name__)


QueryCategory = Literal[
    "planning",
    "public_health",
    "city_government",
    "getting_around",
    "recreation",
    "business",
    "parks",
    "home_property",
    "water_wastewater",
    "housing",
    "events",
    "emergency_services",
    "environment",
    "transit",
    "arts_culture",
    "waste_recycling",
    "cityhousing",
    "construction_permits",
    "property_taxes",
    "community_services",
    "financial_supports",
    "early_years",
    "cemetery_services",
    "accessibility_inclusion",
]


class QueryPreprocessingResult(BaseModel):
    """Structured analysis of a user's query for retrieval."""

    rewritten_query: str = Field(
        min_length=1,
        description=(
            "A clearer version of the original query. Preserve its meaning "
            "and do not add assumptions or facts."
        ),
    )
    alternative_queries: list[str] = Field(
        default_factory=list,
        max_length=2,
        description=(
            "Up to two alternative queries that improve retrieval coverage "
            "without repeating the primary query."
        ),
    )
    categories: list[QueryCategory] = Field(
        default_factory=list,
        max_length=3,
        description=(
            "Up to three relevant categories from the supplied City "
            "of Hamilton category taxonomy."
        ),
    )


@dataclass(frozen=True, slots=True)
class QueryPreprocessingRun:
    """Preprocessing output and API usage telemetry."""

    result: QueryPreprocessingResult
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    estimated_cost_usd: Decimal | float | int | None


class QueryPreprocessor:
    """Rewrite and classify queries using the existing OpenAI client."""

    SIMPLE_MESSAGES: ClassVar[set[str]] = {
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "good morning",
        "good afternoon",
        "good evening",
    }

    INSTRUCTIONS = """
You prepare user questions for retrieval from official City of Hamilton
information.

Rules:
1. Preserve the user's intent, important terms, and proper nouns.
2. Rewrite the question clearly and concisely.
3. Do not answer or invent information.
4. Identify all distinct topics and requested comparisons.
5. The rewritten query must preserve every original topic.
6. Generate zero, one, or two alternative queries as needed.
7. When distinct topics require separate retrieval, actively generate
   multiple queries targeting those topics.
8. Use alternatives to improve coverage of underrepresented topics,
   not merely paraphrase the primary query.
9. Do not omit any original topic from the overall query set.
10. Single-topic questions should normally use one query.
11. Use no more than three queries in total.
12. Select up to three relevant categories from the supplied taxonomy.
13. Do not force alternatives or categories when they add no value.

Keep queries concise and specific.
"""

    def __init__(self, client, model: str) -> None:
        responses = getattr(client, "responses", None)

        if responses is None or not callable(getattr(responses, "parse", None)):
            raise TypeError("OpenAI client must support responses.parse().")

        self.client = client
        self.model = model

    def should_preprocess(self, query: str) -> bool:
        """Skip empty input and simple conversational messages."""

        normalized = " ".join(query.lower().strip().rstrip("!?.").split())

        return bool(normalized) and normalized not in self.SIMPLE_MESSAGES

    def preprocess_with_metrics(
        self,
        query: str,
    ) -> QueryPreprocessingRun | None:
        """Preprocess a query and return its result with usage telemetry."""

        if not self.should_preprocess(query):
            return None

        started_at = perf_counter()

        response = self.client.responses.parse(
            model=self.model,
            instructions=self.INSTRUCTIONS,
            input=query,
            text_format=QueryPreprocessingResult,
            max_output_tokens=220,
            store=False,
        )

        latency_ms = (perf_counter() - started_at) * 1000

        result = response.output_parsed

        if result is None:
            raise ValueError("Query preprocessing returned no parsed result.")

        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)

        estimated_cost = None

        if input_tokens is not None and output_tokens is not None:
            estimated_cost = calculate_cost(
                model=self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        rewritten = result.rewritten_query.strip() != query.strip()

        logger.info(
            "Query preprocessing completed: "
            "model=%s latency_ms=%.2f rewritten=%s "
            "alternatives=%d categories=%d "
            "input_tokens=%s output_tokens=%s estimated_cost_usd=%s",
            self.model,
            latency_ms,
            rewritten,
            len(result.alternative_queries),
            len(result.categories),
            input_tokens,
            output_tokens,
            (f"{estimated_cost:.8f}" if estimated_cost is not None else "unavailable"),
        )

        return QueryPreprocessingRun(
            result=result,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost,
        )

    def preprocess(self, query: str) -> QueryPreprocessingResult | None:
        """Return structured query analysis, or None for simple messages."""

        run = self.preprocess_with_metrics(query)

        return run.result if run is not None else None
