from __future__ import annotations

import math
import os
import unicodedata
from collections import defaultdict
from collections.abc import Sequence

import httpx
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

from carevoice.search import FAQ, SearchResult

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_EMBEDDING_MODEL = "openai/text-embedding-3-small"
DEFAULT_RERANKER_MODEL = "cohere/rerank-v3.5"
DEFAULT_RRF_CONSTANT = 60


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    current: list[str] = []
    for character in text.casefold():
        category = unicodedata.category(character)
        if category[0] in {"L", "N"} or (category[0] == "M" and current):
            current.append(character)
        elif current:
            tokens.append("".join(current))
            current.clear()
    if current:
        tokens.append("".join(current))
    return tokens


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    *,
    constant: int = DEFAULT_RRF_CONSTANT,
) -> list[tuple[int, float]]:
    if constant < 1:
        raise ValueError("RRF constant must be at least 1")

    scores: defaultdict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class OpenRouterClient:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        embedding_model: str | None = None,
        reranker_model: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        load_dotenv()
        key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("openrouter_api_key")
        if not key:
            raise ValueError("Set OPENROUTER_API_KEY in .env before using hybrid search")

        self.embedding_model = embedding_model or os.getenv(
            "OPENROUTER_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        )
        self.reranker_model = reranker_model or os.getenv(
            "OPENROUTER_RERANKER_MODEL", DEFAULT_RERANKER_MODEL
        )
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=OPENROUTER_BASE_URL,
            headers={"Authorization": f"Bearer {key}"},
            timeout=60,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenRouterClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Embedding input must contain non-empty text")

        response = self._client.post(
            "/embeddings",
            json={"model": self.embedding_model, "input": list(texts)},
        )
        response.raise_for_status()
        body = response.json()
        records = body.get("data") if isinstance(body, dict) else None
        if not isinstance(records, list) or len(records) != len(texts):
            raise ValueError("OpenRouter returned an unexpected embeddings response")

        ordered: list[list[float] | None] = [None] * len(texts)
        for fallback_index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError("OpenRouter returned an invalid embedding record")
            index = record.get("index", fallback_index)
            vector = record.get("embedding")
            if (
                type(index) is not int
                or not 0 <= index < len(texts)
                or not isinstance(vector, list)
                or not vector
                or any(type(value) not in (int, float) for value in vector)
            ):
                raise ValueError("OpenRouter returned an invalid embedding vector")
            values = [float(value) for value in vector]
            norm = math.sqrt(sum(value * value for value in values))
            if norm == 0:
                raise ValueError("OpenRouter returned a zero-length embedding")
            ordered[index] = [value / norm for value in values]

        vectors = [vector for vector in ordered if vector is not None]
        if len(vectors) != len(texts):
            raise ValueError("OpenRouter omitted one or more embeddings")
        return vectors

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        if not query.strip() or not documents or any(not item.strip() for item in documents):
            raise ValueError("Reranking requires a query and non-empty documents")
        if not 1 <= top_n <= len(documents):
            raise ValueError("top_n must be between 1 and the number of documents")

        response = self._client.post(
            "/rerank",
            json={
                "model": self.reranker_model,
                "query": query,
                "documents": list(documents),
                "top_n": top_n,
            },
        )
        response.raise_for_status()
        body = response.json()
        records = body.get("results") if isinstance(body, dict) else None
        if not isinstance(records, list) or len(records) < top_n:
            raise ValueError("OpenRouter returned an unexpected rerank response")

        ranked: list[tuple[int, float]] = []
        seen: set[int] = set()
        for record in records[:top_n]:
            if not isinstance(record, dict):
                raise ValueError("OpenRouter returned an invalid rerank result")
            index = record.get("index")
            score = record.get("relevance_score")
            if (
                type(index) is not int
                or not 0 <= index < len(documents)
                or index in seen
                or type(score) not in (int, float)
            ):
                raise ValueError("OpenRouter returned an invalid rerank result")
            seen.add(index)
            ranked.append((index, float(score)))
        return ranked

    def chat_completion(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        if not model.strip() or not system_prompt.strip() or not user_prompt.strip():
            raise ValueError("Chat completion requires a model and non-empty prompts")

        response = self._client.post(
            "/chat/completions",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
                "max_tokens": 300,
            },
        )
        response.raise_for_status()
        body = response.json()
        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("OpenRouter returned an unexpected chat completion response")
        message = choices[0].get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ValueError("OpenRouter returned an empty chat completion")
        return content.strip()


def build_bm25(faqs: Sequence[FAQ]) -> BM25Okapi:
    if not faqs:
        raise ValueError("At least one FAQ is required")
    return BM25Okapi([tokenize(f"{faq.question} {faq.answer}") for faq in faqs])


def hybrid_candidates(
    query: str,
    faqs: Sequence[FAQ],
    bm25: BM25Okapi,
    document_vectors: Sequence[Sequence[float]],
    query_vector: Sequence[float],
    *,
    limit: int = 20,
) -> list[SearchResult]:
    if not query.strip():
        raise ValueError("Search query must not be empty")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if len(faqs) != len(document_vectors):
        raise ValueError("Each FAQ must have one document embedding")
    if not faqs:
        raise ValueError("At least one FAQ is required")
    if any(len(vector) != len(query_vector) for vector in document_vectors):
        raise ValueError("Query and document embedding dimensions must match")

    dense_scores = [
        sum(left * right for left, right in zip(vector, query_vector, strict=True))
        for vector in document_vectors
    ]
    dense_ranking = sorted(range(len(faqs)), key=lambda index: (-dense_scores[index], index))[
        :limit
    ]
    keyword_scores = bm25.get_scores(tokenize(query))
    keyword_ranking = sorted(
        range(len(faqs)), key=lambda index: (-keyword_scores[index], index)
    )[:limit]
    fused = reciprocal_rank_fusion([dense_ranking, keyword_ranking])[:limit]
    return [
        SearchResult(
            id=faqs[index].id,
            question=faqs[index].question,
            answer=faqs[index].answer,
            score=score,
        )
        for index, score in fused
    ]


def rerank_candidates(
    client: OpenRouterClient,
    query: str,
    candidates: Sequence[SearchResult],
    *,
    limit: int = 5,
) -> list[SearchResult]:
    if not candidates:
        return []
    selected = candidates[:20]
    count = min(limit, len(selected))
    ranked = client.rerank(
        query,
        [f"{result.question}\n{result.answer}" for result in selected],
        top_n=count,
    )
    return [
        SearchResult(
            id=selected[index].id,
            question=selected[index].question,
            answer=selected[index].answer,
            score=score,
        )
        for index, score in ranked
    ]
