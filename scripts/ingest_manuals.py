from __future__ import annotations

import argparse

from carevoice.ingestion import (
    DEFAULT_MANUALS_PATH,
    DEFAULT_MODEL_NAME,
    DEFAULT_QDRANT_PATH,
    ChunkStrategy,
    ingest_directory,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Parse, chunk, embed, and store CareVoice manual PDFs."
    )
    parser.add_argument("--pdf-dir", default=DEFAULT_MANUALS_PATH)
    parser.add_argument("--db", default=DEFAULT_QDRANT_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--collection", default="carevoice_manuals")
    parser.add_argument("--chunk-size", type=int, default=500, help="Maximum words per chunk.")
    parser.add_argument(
        "--overlap",
        type=int,
        default=75,
        help="Overlapping words for fixed chunks.",
    )
    parser.add_argument(
        "--strategy",
        choices=("fixed", "heading", "both"),
        default="both",
        help="Chunk with fixed word windows, heading/paragraph boundaries, or both.",
    )
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be at least 1")
    if args.overlap < 0 or args.overlap >= args.chunk_size:
        parser.error("--overlap must be non-negative and smaller than --chunk-size")

    strategies: tuple[ChunkStrategy, ...] = (
        ("fixed", "heading") if args.strategy == "both" else (args.strategy,)
    )
    for strategy in strategies:
        chunks = ingest_directory(
            args.pdf_dir,
            strategy=strategy,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            qdrant_path=args.db,
            model_name=args.model,
            collection_name=args.collection,
        )
        average_size = sum(chunk.word_count for chunk in chunks) / len(chunks)
        print(
            f"{strategy}: stored {len(chunks)} chunks "
            f"(average {average_size:.1f} words) in {args.db}/{args.collection}_{strategy}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
