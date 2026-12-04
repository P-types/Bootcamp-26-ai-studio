from __future__ import annotations

import argparse
import sys

from carevoice.rag import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_COLLECTION,
    DEFAULT_SCORE_THRESHOLD,
    answer_question,
)
from carevoice.search import DEFAULT_MODEL_NAME, DEFAULT_QDRANT_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description="Answer a question using cited manual evidence.")
    parser.add_argument("question")
    parser.add_argument("--db", default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--score-threshold", type=float, default=DEFAULT_SCORE_THRESHOLD)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if not -1 <= args.score_threshold <= 1:
        parser.error("--score-threshold must be between -1 and 1")

    try:
        result = answer_question(
            args.question,
            qdrant_path=args.db,
            collection_name=args.collection,
            embedding_model=args.embedding_model,
            chat_model=args.chat_model,
            limit=args.limit,
            score_threshold=args.score_threshold,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"RAG failed: {exc}", file=sys.stderr)
        return 2

    print(result.answer)
    if result.refused:
        print(f"Refusal reason: {result.reason}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
