from __future__ import annotations

import argparse
from pathlib import Path

from carevoice.hybrid_search import (
    OpenRouterClient,
    build_bm25,
    hybrid_candidates,
    rerank_candidates,
)
from carevoice.search import (
    DEFAULT_MODEL_NAME,
    DEFAULT_QDRANT_PATH,
    EvaluationQuery,
    SearchResult,
    hit_rate_at_k,
    load_faqs,
    load_test_queries,
    search_many,
)


def _hit(query: EvaluationQuery, results: list[SearchResult], *, k: int = 3) -> bool:
    return query.expected_answer_id in {result.id for result in results[:k]}


def _write_report(
    path: Path,
    queries: list[EvaluationQuery],
    baseline: list[list[SearchResult]],
    hybrid: list[list[SearchResult]],
    reranked: list[list[SearchResult]],
    *,
    embedding_model: str,
    reranker_model: str,
) -> None:
    baseline_rate = hit_rate_at_k(queries, baseline, k=3)
    hybrid_rate = hit_rate_at_k(queries, hybrid, k=3)
    reranked_rate = hit_rate_at_k(queries, reranked, k=3)
    rows = [
        "| Query | Expected | Baseline top-3 | Hybrid top-3 | Hybrid + rerank top-3 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for query, old, fused, final in zip(
        queries, baseline, hybrid, reranked, strict=True
    ):
        rows.append(
            "| {question} | {expected} | {baseline} | {hybrid} | {reranked} |".format(
                question=query.question.replace("|", "\\|"),
                expected=query.expected_answer_id,
                baseline=_format_results(old, query),
                hybrid=_format_results(fused, query),
                reranked=_format_results(final, query),
            )
        )

    path.write_text(
        "\n".join(
            [
                "# CareVoice retrieval benchmark",
                "",
                "Measured with the 10 labeled queries in `data/day9_test_queries.json`.",
                "A hit means the expected FAQ ID appears in the top three results.",
                "The baseline uses the existing local MiniLM/Qdrant dense search; hybrid",
                "uses OpenRouter embeddings plus BM25 with reciprocal-rank fusion; the",
                "final column reranks the fused top 20 using OpenRouter's rerank API.",
                "",
                f"- OpenRouter embedding model: `{embedding_model}`",
                f"- OpenRouter reranker: `{reranker_model}`",
                f"- Baseline hit-rate@3: **{baseline_rate:.0%}** ({sum(_hit(q, r) for q, r in zip(queries, baseline, strict=True))}/{len(queries)})",
                f"- Hybrid hit-rate@3: **{hybrid_rate:.0%}** ({sum(_hit(q, r) for q, r in zip(queries, hybrid, strict=True))}/{len(queries)})",
                f"- Hybrid + rerank hit-rate@3: **{reranked_rate:.0%}** ({sum(_hit(q, r) for q, r in zip(queries, reranked, strict=True))}/{len(queries)})",
                "",
                *rows,
                "",
                "Tamil query translations should be reviewed by a Tamil-speaking teammate.",
                "OpenRouter API calls may incur usage charges.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _format_results(results: list[SearchResult], query: EvaluationQuery) -> str:
    ids = ", ".join(result.id for result in results[:3]) or "(none)"
    mark = " ✅" if _hit(query, results) else ""
    return f"{ids}{mark}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare baseline, hybrid, and OpenRouter-reranked FAQ retrieval."
    )
    parser.add_argument("--queries", default="data/day9_test_queries.json")
    parser.add_argument("--db", default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--baseline-model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output", default="benchmark.md")
    args = parser.parse_args()

    faqs = load_faqs()
    queries = load_test_queries(args.queries)
    baseline = search_many(
        [query.question for query in queries],
        qdrant_path=args.db,
        model_name=args.baseline_model,
        limit=3,
    )

    with OpenRouterClient() as client:
        texts = [
            f"{faq.question}\n{faq.answer}"
            for faq in faqs
        ] + [query.question for query in queries]
        vectors = client.embed(texts)
        document_vectors = vectors[: len(faqs)]
        query_vectors = vectors[len(faqs) :]
        bm25 = build_bm25(faqs)

        hybrid = [
            hybrid_candidates(
                query.question,
                faqs,
                bm25,
                document_vectors,
                query_vector,
                limit=20,
            )
            for query, query_vector in zip(queries, query_vectors, strict=True)
        ]
        reranked = [
            rerank_candidates(client, query.question, candidates, limit=5)
            for query, candidates in zip(queries, hybrid, strict=True)
        ]
        _write_report(
            Path(args.output),
            queries,
            baseline,
            hybrid,
            reranked,
            embedding_model=client.embedding_model,
            reranker_model=client.reranker_model,
        )

    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
