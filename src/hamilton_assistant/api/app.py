from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI
from starlette.concurrency import run_in_threadpool

from hamilton_assistant.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
)
from hamilton_assistant.api.service import (
    ChatService,
    create_chat_service,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and clean up application services."""

    app.state.chat_service = create_chat_service()
    yield


app = FastAPI(
    title="Hamilton City Assistant API",
    description="Backend API for the Hamilton City Assistant.",
    version="0.1.0",
    lifespan=lifespan,
)


def get_chat_service() -> ChatService:
    """Provide the chat service to API endpoints."""

    return app.state.chat_service


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Check whether the API service is responding."""

    return HealthResponse(
        status="healthy",
        service="hamilton-city-assistant",
    )


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> ChatResponse:
    """Generate an assistant response for a resident's message."""

    result = await run_in_threadpool(
        service.reply,
        request.message,
        request.conversation_id,
    )

    return ChatResponse(**result)
