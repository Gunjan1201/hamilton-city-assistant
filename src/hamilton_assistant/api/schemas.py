from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response returned by the API health endpoint."""

    status: str
    service: str


class ChatRequest(BaseModel):
    """Request submitted by the frontend."""

    message: str = Field(
        min_length=1,
        max_length=4000,
        description="The resident's message.",
    )
    conversation_id: str | None = Field(
        default=None,
        max_length=100,
        description="Existing conversation identifier, if available.",
    )


class ChatResponse(BaseModel):
    """Response returned by the chat endpoint."""

    conversation_id: str
    answer: str
    status: str = "completed"
