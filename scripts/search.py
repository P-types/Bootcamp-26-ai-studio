from __future__ import annotations

import argparse
from collections.abc import Sequence

from carevoice.search import (
    DEFAULT_MODEL_NAME,
    DEFAULT_QDRANT_PATH,
    DEFAULT_QUERY_PATH,
    SearchResult,
    hit_rate_at_k,
    load_test_queries,
    search_many,
    search_faqs,
)


def _print_results(
    question: str,
    expected_id: str | None,
    results: Sequence[SearchResult],
    k: int,
) -> bool:
    print(f"\nQuery: {question}")
    if expected_id is None:
        print(f"Top {k} matches:")
    else:
        print(f"Expected: {expected_id} | Top {k}:")

    for rank, result in enumerate(results, start=1):
        print(f"{rank}. {result.id} (cosine={result.score:.3f}) - {result.question}")
        print(f"   {result.answer}")

    return expected_id in {result.id for result in results[:k]} if expected_id else False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Search CareVoice FAQs or evaluate the 10 saved test queries."
    )
    parser.add_argument("question", nargs="?", help="Search question; omit to run evaluation.")
    parser.add_argument("--db", default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--queries", default=DEFAULT_QUERY_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    if args.question:
        results = search_faqs(
            args.question,
            qdrant_path=args.db,
            model_name=args.model,
            limit=args.top_k,
        )
        _print_results(args.question, None, results, args.top_k)
        return 0

    queries = load_test_queries(args.queries)
    ranked_results = search_many(
        [query.question for query in queries],
        qdrant_path=args.db,
        model_name=args.model,
        limit=args.top_k,
    )
    hits = sum(
        _print_results(query.question, query.expected_answer_id, results, args.top_k)
        for query, results in zip(queries, ranked_results, strict=True)
    )
    rate = hit_rate_at_k(queries, ranked_results, k=args.top_k)
    print(f"\nHit-rate@{args.top_k}: {hits}/{len(queries)} = {rate:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
