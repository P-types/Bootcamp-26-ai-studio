from __future__ import annotations

import argparse
from pathlib import Path

from carevoice.ingestion import (
    DEFAULT_MODEL_NAME,
    DEFAULT_QDRANT_PATH,
)
from carevoice.ingestion_eval import hit_rate_at_k, load_relevant_pages
from carevoice.search import DEFAULT_QUERY_PATH, load_test_queries

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_PATH = PROJECT_ROOT / "comparison.md"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare manual chunk collections with the same 10 CareVoice questions."
    )
    parser.add_argument("--db", default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--collection", default="carevoice_manuals")
    parser.add_argument("--queries", default=DEFAULT_QUERY_PATH)
    parser.add_argument(
        "--labels",
        help="JSON list mapping each question to relevant_pages [{source, page}].",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    queries = load_test_queries(args.queries)
    labels = (
        load_relevant_pages(args.labels, [query.question for query in queries])
        if args.labels
        else None
    )
    query_vectors = None
    if labels is not None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.model)
        query_vectors = model.encode(
            [query.question for query in queries],
            normalize_embeddings=True,
        )

    from qdrant_client import QdrantClient

    client = QdrantClient(path=str(args.db))
    try:
        results: dict[str, dict[str, float | int | str]] = {}
        for strategy in ("fixed", "heading"):
            collection = f"{args.collection}_{strategy}"
            if not client.collection_exists(collection):
                raise ValueError(f"Missing Qdrant collection: {collection}; run ingestion first")

            total_words = 0
            chunk_count = 0
            chunk_settings: set[tuple[int, int]] = set()
            offset = None
            while True:
                points, offset = client.scroll(
                    collection_name=collection,
                    offset=offset,
                    limit=1000,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in points:
                    if point.payload is None or not isinstance(
                        point.payload.get("word_count"), int
                    ):
                        raise ValueError(f"Chunk in {collection} is missing word_count metadata")
                    chunk_size = point.payload.get("chunk_size")
                    overlap = point.payload.get("overlap")
                    if not isinstance(chunk_size, int) or not isinstance(overlap, int):
                        raise ValueError(
                            f"Chunk in {collection} is missing chunk settings metadata"
                        )
                    chunk_settings.add((chunk_size, overlap))
                    total_words += point.payload["word_count"]
                    chunk_count += 1
                if offset is None:
                    break
            if chunk_count == 0:
                raise ValueError(f"Qdrant collection is empty: {collection}")
            if len(chunk_settings) != 1:
                raise ValueError(f"Collection {collection} contains mixed chunk settings")
            chunk_size, overlap = next(iter(chunk_settings))

            hit_rate = "Not measured"
            if labels is not None:
                retrieved_pages: list[list[tuple[str, int]]] = []
                if query_vectors is None:
                    raise RuntimeError("Query vectors are unavailable despite relevance labels")
                for vector in query_vectors:
                    response = client.query_points(
                        collection_name=collection,
                        query=vector.tolist(),
                        limit=args.top_k,
                        with_payload=True,
                    )
                    pages: list[tuple[str, int]] = []
                    for point in response.points:
                        if point.payload is None:
                            raise ValueError(f"Search result in {collection} has no payload")
                        source = point.payload.get("source")
                        page_number = point.payload.get("page")
                        if not isinstance(source, str) or not isinstance(page_number, int):
                            raise ValueError(
                                f"Search result in {collection} lacks source/page metadata"
                            )
                        pages.append((source, page_number))
                    retrieved_pages.append(pages)
                hit_rate = hit_rate_at_k(
                    [labels[query.question] for query in queries],
                    retrieved_pages,
                )

            results[strategy] = {
                "count": chunk_count,
                "average": total_words / chunk_count,
                "hit_rate": hit_rate,
                "chunk_size": chunk_size,
                "overlap": overlap,
            }
    finally:
        client.close()

    fixed = results["fixed"]
    heading = results["heading"]
    if isinstance(fixed["hit_rate"], float):
        fixed_hit_rate = f'{fixed["hit_rate"]:.0%}'
        heading_hit_rate = f'{heading["hit_rate"]:.0%}'
    else:
        fixed_hit_rate = heading_hit_rate = "Not measured (no manual labels)"
    report = f"""# Day 8 · Manual chunking comparison

Evaluation uses the same {len(queries)} questions from `{Path(args.queries).name}`.
Hit-rate@{args.top_k} counts a question as a hit when one of its manually labeled
relevant source/page pairs appears in the top {args.top_k} retrieved chunks.

| Strategy | Hit-rate@{args.top_k} | Average chunk size |
|---|---:|---:|
| Fixed ({fixed["chunk_size"]} words, {fixed["overlap"]}-word overlap) | {fixed_hit_rate} | {fixed["average"]:.1f} words ({fixed["count"]} chunks) |
| Heading + paragraph ({heading["chunk_size"]}-word maximum) | {heading_hit_rate} | {heading["average"]:.1f} words ({heading["count"]} chunks) |

"""
    if labels is None:
        report += (
            "Hit-rates were not measured because no manual-specific relevance labels were "
            "provided. Create a JSON list with one record per question and a non-empty "
            '`"relevant_pages": [{"source": "manual.pdf", "page": 1}]` array, then rerun '
            "with `--labels path/to/labels.json`.\n"
        )
    else:
        report += "All scores use the same manual-specific source/page labels.\n"

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(f"Wrote comparison for {len(queries)} questions to {report_path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
