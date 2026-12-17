
from dataclasses import dataclass
from datetime import datetime, timezone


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

    @classmethod
    def create(
        cls,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float = 0.0,
        estimated_cost: float | None = None,
        status: str = "success",
    ) -> "ModelTrace":
        return cls(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            estimated_cost=estimated_cost,
            status=status,
            created_at=datetime.now(timezone.utc),
        )
