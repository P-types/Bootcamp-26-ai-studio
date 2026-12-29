from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from carevoice.rag import RAGAnswer, answer_question

logger = logging.getLogger("carevoice.api")

app = FastAPI(
    title="CareVoice RAG API",
    description="Grounded CareVoice answers with citation and guardrail validation.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=20)
    score_threshold: float = Field(default=0.35, ge=-1, le=1)


class Citation(BaseModel):
    source: str
    page: int


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool
    reason: str | None = None


class HealthResponse(BaseModel):
    status: str


class FeedbackRequest(BaseModel):
    message_id: UUID
    rating: Literal["up", "down"]


class FeedbackResponse(BaseModel):
    status: Literal["saved"]


@app.middleware("http")
async def log_requests(request: Request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "request method=%s path=%s status=%s duration_ms=%.2f",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


def _sse(event: str, payload: object) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _event_stream(payload: AskRequest) -> Iterator[str]:
    yield _sse("status", {"message": "Searching manuals and validating citations"})
    try:
        answer = answer_question(
            payload.question,
            limit=payload.limit,
            score_threshold=payload.score_threshold,
        )
    except FileNotFoundError:
        yield _sse("error", {"detail": "RAG evidence store is unavailable"})
        return
    except ValueError as exc:
        yield _sse("error", {"detail": str(exc)})
        return

    for start in range(0, len(answer.answer), 24):
        yield _sse("delta", {"text": answer.answer[start : start + 24]})

    citations = [
        {"source": source, "page": page}
        for source, page in answer.citations
    ]
    yield _sse("citations", citations)
    yield _sse("done", {"refused": answer.refused, "reason": answer.reason})


def require_api_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> str:
    expected = os.getenv("CAREVOICE_API_KEY")
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="CAREVOICE_API_KEY is not configured",
        )
    if x_api_key != expected:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-API-Key",
            headers={"WWW-Authenticate": "API-Key"},
        )
    return x_api_key


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/ask", response_model=AskResponse)
def ask(
    payload: AskRequest,
    api_key: Annotated[str, Depends(require_api_key)],
    request: Request,
) -> AskResponse | StreamingResponse:
    del api_key
    if "text/event-stream" in request.headers.get("accept", ""):
        return StreamingResponse(
            _event_stream(payload),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    try:
        result: RAGAnswer = answer_question(
            payload.question,
            limit=payload.limit,
            score_threshold=payload.score_threshold,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="RAG evidence store is unavailable",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return AskResponse(
        answer=result.answer,
        citations=[
            Citation(source=source, page=page)
            for source, page in result.citations
        ],
        refused=result.refused,
        reason=result.reason,
    )


def _save_feedback(feedback: FeedbackRequest) -> None:
    database_path = Path(
        os.getenv("CAREVOICE_FEEDBACK_DB", "data/feedback.sqlite3")
    )
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                message_id TEXT PRIMARY KEY,
                rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            INSERT INTO feedback (message_id, rating)
            VALUES (?, ?)
            ON CONFLICT(message_id) DO UPDATE SET
                rating = excluded.rating,
                created_at = CURRENT_TIMESTAMP
            """,
            (str(feedback.message_id), feedback.rating),
        )


@app.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(
    payload: FeedbackRequest,
    api_key: Annotated[str, Depends(require_api_key)],
) -> FeedbackResponse:
    del api_key
    _save_feedback(payload)
    return FeedbackResponse(status="saved")
