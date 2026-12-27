import json
import logging
import os
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from hamilton_assistant.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
)
from hamilton_assistant.api.service import (
    ChatService,
    ConversationNotFoundError,
    create_chat_service,
)
from hamilton_assistant.db.quota_repository import QuotaExceededError
from hamilton_assistant.providers import NonRetryableError, RetryableError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GENERIC_ERROR_MESSAGE = (
    "The assistant could not complete this response. Please try again."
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


def get_allowed_origins() -> list[str]:
    """Read allowed frontend origins from the environment."""

    configured_origins = os.getenv(
        "HAMILTON_CORS_ORIGINS",
        "https://the-hammer-assistant.netlify.app/, http://localhost:5173",
    )

    return [
        origin.strip().rstrip("/")
        for origin in configured_origins.split(",")
        if origin.strip()
    ]


app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


def get_chat_service() -> ChatService:
    """Provide the chat service to API endpoints."""

    return app.state.chat_service


def format_sse(event: str, data: dict) -> str:
    """Format a server-sent event."""

    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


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

    try:
        result = await run_in_threadpool(
            service.reply,
            request.message,
            request.conversation_id,
        )

    except QuotaExceededError as error:
        raise HTTPException(
            status_code=429,
            detail="Daily token quota exceeded. Please try again tomorrow.",
        ) from error

    except ConversationNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="The requested conversation was not found.",
        ) from error

    except (RetryableError, NonRetryableError) as error:
        logger.warning("Provider request failed: %s", error)

        raise HTTPException(
            status_code=503,
            detail=GENERIC_ERROR_MESSAGE,
        ) from error

    except ValueError as error:
        logger.exception("Invalid configuration or request during chat.")

        raise HTTPException(
            status_code=500,
            detail=GENERIC_ERROR_MESSAGE,
        ) from error

    except Exception as error:
        logger.exception("Unexpected error during chat.")

        raise HTTPException(
            status_code=500,
            detail=GENERIC_ERROR_MESSAGE,
        ) from error

    return ChatResponse(**result)


@app.post("/api/v1/chat/stream")
async def chat_stream(
    request: ChatRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> StreamingResponse:
    """Stream an assistant response and its source citations."""

    def generate_events():
        stream: Iterator[str] | None = None

        try:
            conversation_id, stream, sources = service.stream_reply_with_sources(
                request.message,
                request.conversation_id,
            )

            yield format_sse(
                "start",
                {"conversation_id": conversation_id},
            )

            for chunk in stream:
                yield format_sse("token", {"text": chunk})

            yield format_sse("sources", {"sources": sources})

            yield format_sse("done", {"status": "completed"})

        except QuotaExceededError:
            yield format_sse(
                "error",
                {"message": ("Daily token quota exceeded. Please try again tomorrow.")},
            )

        except ConversationNotFoundError:
            yield format_sse(
                "error",
                {"message": "The requested conversation was not found."},
            )

        except (RetryableError, NonRetryableError) as error:
            logger.warning("Streaming provider request failed: %s", error)

            yield format_sse(
                "error",
                {"message": "The assistant could not complete this response."},
            )

        except ValueError:
            logger.exception("Invalid configuration or request during streaming.")

            yield format_sse(
                "error",
                {"message": "The assistant could not complete this response."},
            )

        except Exception:
            logger.exception("Unexpected error during streaming.")

            yield format_sse(
                "error",
                {"message": "The assistant could not complete this response."},
            )

        finally:
            if stream is not None:
                close = getattr(stream, "close", None)

                if close is not None:
                    close()

    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
