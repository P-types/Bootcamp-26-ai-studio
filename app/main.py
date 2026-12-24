from __future__ import annotations

import logging
import os
import time
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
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
) -> AskResponse:
    del api_key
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
