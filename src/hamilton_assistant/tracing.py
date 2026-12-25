from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from hamilton_assistant.retrieval.models import HybridRankedChunk


@dataclass(frozen=True)
class ModelTrace:
    """Stores observability data for one model request."""

    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost: float | None
    status: str
    created_at: datetime
    context_trace_id: str | None = None

    @classmethod
    def create(
        cls,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
        estimated_cost: float | None = None,
        status: str = "success",
        context_trace_id: str | None = None,
    ) -> ModelTrace:
        return cls(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            estimated_cost=estimated_cost,
            status=status,
            created_at=datetime.now(UTC),
            context_trace_id=context_trace_id,
        )


@dataclass(frozen=True)
class ContextTrace:
    """Stores the exact context assembled for one model request."""

    trace_id: str
    messages: list[dict]
    included_history: list[dict]
    dropped_history: list[dict]
    included_retrieved: list[HybridRankedChunk]
    dropped_retrieved: list[HybridRankedChunk]
    included_memory_summary: str | None
    estimated_input_tokens: int
    created_at: datetime

    @classmethod
    def create(cls, assembly) -> ContextTrace:
        """Create a context trace from a completed context assembly."""

        return cls(
            trace_id=str(uuid4()),
            messages=assembly.messages,
            included_history=assembly.included_history,
            dropped_history=assembly.dropped_history,
            included_retrieved=assembly.included_retrieved,
            dropped_retrieved=assembly.dropped_retrieved,
            included_memory_summary=assembly.included_memory_summary,
            estimated_input_tokens=assembly.estimated_input_tokens,
            created_at=datetime.now(UTC),
        )
