from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FAQ_PATH = PROJECT_ROOT / "data" / "faqs.json"
DEFAULT_QUERY_PATH = PROJECT_ROOT / "data" / "test_queries.json"
DEFAULT_QDRANT_PATH = PROJECT_ROOT / "data" / "qdrant"
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION = "carevoice_faqs"


@dataclass(frozen=True)
class FAQ:
    id: str
    question: str
    answer: str


@dataclass(frozen=True)
class EvaluationQuery:
    question: str
    expected_answer_id: str


@dataclass(frozen=True)
class SearchResult:
    id: str
    question: str
    answer: str
    score: float


def _read_json(path: str | Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_faqs(path: str | Path = DEFAULT_FAQ_PATH) -> list[FAQ]:
    records = _read_json(path)
    if not isinstance(records, list) or not records:
        raise ValueError("FAQ data must be a non-empty JSON list")

    faqs: list[FAQ] = []
    seen_ids: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"FAQ at index {index} must be a JSON object")
        faq_id = record.get("id")
        question = record.get("question")
        answer = record.get("answer")
        if (
            not isinstance(faq_id, str)
            or not faq_id.strip()
            or not isinstance(question, str)
            or not question.strip()
            or not isinstance(answer, str)
            or not answer.strip()
        ):
            raise ValueError(f"FAQ at index {index} must have non-empty id, question, and answer")
        if faq_id in seen_ids:
            raise ValueError(f"Duplicate FAQ id: {faq_id}")
        seen_ids.add(faq_id)
        faqs.append(FAQ(faq_id, question, answer))

    return faqs


def load_test_queries(path: str | Path = DEFAULT_QUERY_PATH) -> list[EvaluationQuery]:
    records = _read_json(path)
    if not isinstance(records, list) or not records:
        raise ValueError("Test query data must be a non-empty JSON list")

    queries: list[EvaluationQuery] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Test query at index {index} must be a JSON object")
        question = record.get("question")
        expected_answer_id = record.get("expected_answer_id")
        if (
            not isinstance(question, str)
            or not question.strip()
            or not isinstance(expected_answer_id, str)
            or not expected_answer_id.strip()
        ):
            raise ValueError(
                f"Test query at index {index} must have non-empty question and expected_answer_id"
            )
        queries.append(EvaluationQuery(question, expected_answer_id))

    return queries


def embed_faqs(
    *,
    faq_path: str | Path = DEFAULT_FAQ_PATH,
    qdrant_path: str | Path = DEFAULT_QDRANT_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    collection_name: str = DEFAULT_COLLECTION,
) -> int:
    from qdrant_client import QdrantClient, models
    from sentence_transformers import SentenceTransformer

    faqs = load_faqs(faq_path)
    model = SentenceTransformer(model_name)
    texts = [f"{faq.question} {faq.answer}" for faq in faqs]
    vectors = model.encode(texts, normalize_embeddings=True)

    Path(qdrant_path).parent.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(qdrant_path))
    try:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=model.get_sentence_embedding_dimension(),
                distance=models.Distance.COSINE,
            ),
        )
        client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=index,
                    vector=vector.tolist(),
                    payload={
                        "faq_id": faq.id,
                        "question": faq.question,
                        "answer": faq.answer,
                    },
                )
                for index, (faq, vector) in enumerate(zip(faqs, vectors, strict=True))
            ],
        )
    finally:
        client.close()

    return len(faqs)


def search_faqs(
    question: str,
    *,
    qdrant_path: str | Path = DEFAULT_QDRANT_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    collection_name: str = DEFAULT_COLLECTION,
    limit: int = 3,
) -> list[SearchResult]:
    return search_many(
        [question],
        qdrant_path=qdrant_path,
        model_name=model_name,
        collection_name=collection_name,
        limit=limit,
    )[0]


def search_many(
    questions: Sequence[str],
    *,
    qdrant_path: str | Path = DEFAULT_QDRANT_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    collection_name: str = DEFAULT_COLLECTION,
    limit: int = 3,
) -> list[list[SearchResult]]:
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer

    if not questions:
        raise ValueError("At least one search question is required")
    if any(not question.strip() for question in questions):
        raise ValueError("Search questions must not be empty")
    if limit < 1:
        raise ValueError("limit must be at least 1")

    model = SentenceTransformer(model_name)
    query_vectors = model.encode(list(questions), normalize_embeddings=True)
    client = QdrantClient(path=str(qdrant_path))
    try:
        ranked_results: list[list[SearchResult]] = []
        for vector in query_vectors:
            response = client.query_points(
                collection_name=collection_name,
                query=vector.tolist(),
                limit=limit,
                with_payload=True,
            )
            results: list[SearchResult] = []
            for point in response.points:
                if point.payload is None:
                    raise ValueError("Qdrant returned a result without its FAQ payload")
                results.append(
                    SearchResult(
                        id=point.payload["faq_id"],
                        question=point.payload["question"],
                        answer=point.payload["answer"],
                        score=point.score,
                    )
                )
            ranked_results.append(results)
        return ranked_results
    finally:
        client.close()


def hit_rate_at_k(
    queries: Sequence[EvaluationQuery],
    ranked_results: Iterable[Sequence[SearchResult]],
    *,
    k: int = 3,
) -> float:
    if k < 1:
        raise ValueError("k must be at least 1")
    results = list(ranked_results)
    if not queries:
        raise ValueError("At least one test query is required")
    if len(queries) != len(results):
        raise ValueError("Each test query must have exactly one ranked result list")

    hits = sum(
        query.expected_answer_id in {result.id for result in ranked[:k]}
        for query, ranked in zip(queries, results, strict=True)
    )
    return hits / len(queries)
