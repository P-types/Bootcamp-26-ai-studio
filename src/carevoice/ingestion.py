from __future__ import annotations

import hashlib
import re
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ChunkStrategy = Literal["fixed", "heading"]
DEFAULT_MANUALS_PATH = Path(__file__).resolve().parents[2] / "data" / "manuals"
DEFAULT_QDRANT_PATH = Path(__file__).resolve().parents[2] / "data" / "qdrant"
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class SectionText:
    source: str
    page: int
    section: str
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    id: str
    text: str
    source: str
    page: int
    section: str
    strategy: ChunkStrategy
    chunk_size: int
    overlap: int
    word_count: int

    def metadata(self) -> dict[str, str | int]:
        return {
            "source": self.source,
            "page": self.page,
            "section": self.section,
            "strategy": self.strategy,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "text": self.text,
            "word_count": self.word_count,
        }


def parse_pdf(path: str | Path) -> list[SectionText]:
    """Extract page text and table rows, retaining page and heading metadata."""
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)

    import pymupdf

    sections: list[SectionText] = []
    current_heading = "Document"
    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            blocks = page.get_text("dict")["blocks"]
            spans = [
                span
                for block in blocks
                if block.get("type") == 0
                for line in block.get("lines", [])
                for span in line.get("spans", [])
                if span.get("text", "").strip()
            ]
            median_size = statistics.median(span["size"] for span in spans) if spans else 0
            page_sections: list[tuple[str, list[str]]] = []
            section_lines: list[str] = []

            def flush_section() -> None:
                text = "\n".join(section_lines).strip()
                if text:
                    page_sections.append((current_heading, [text]))
                    section_lines.clear()

            for block in blocks:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    line_spans = [
                        span for span in line.get("spans", []) if span.get("text", "").strip()
                    ]
                    text = "".join(span["text"] for span in line_spans).strip()
                    if not text:
                        continue
                    font_size = max(span["size"] for span in line_spans)
                    bold = any(span["flags"] & 16 for span in line_spans)
                    is_heading = (
                        len(text.split()) <= 14
                        and (
                            (median_size > 0 and font_size >= median_size * 1.2)
                            or (bold and median_size > 0 and font_size >= median_size * 0.95)
                        )
                    )
                    if is_heading:
                        flush_section()
                        current_heading = text
                    else:
                        section_lines.append(text)
            flush_section()

            table_finder = getattr(page, "find_tables", None)
            if table_finder is not None:
                for table in table_finder().tables:
                    rows = table.extract()
                    rendered_rows = [
                        " | ".join((cell or "").strip() for cell in row)
                        for row in rows
                    ]
                    table_text = "\n".join(row for row in rendered_rows if row.strip(" |"))
                    if table_text.strip():
                        page_sections.append(("Tables", [table_text]))

            for heading, contents in page_sections:
                sections.append(
                    SectionText(
                        source=pdf_path.name,
                        page=page_number,
                        section=heading,
                        text="\n".join(contents),
                    )
                )

    if not sections:
        raise ValueError(f"No extractable text or tables found in {pdf_path}")
    return sections


def _fixed_text_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def _heading_text_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0
    for paragraph in paragraphs:
        paragraph_words = len(paragraph.split())
        if paragraph_words > chunk_size:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_words = 0
            chunks.extend(_fixed_text_chunks(paragraph, chunk_size, overlap))
        elif current and current_words + paragraph_words > chunk_size:
            chunks.append("\n\n".join(current))
            current = [paragraph]
            current_words = paragraph_words
        else:
            current.append(paragraph)
            current_words += paragraph_words
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_sections(
    sections: list[SectionText],
    *,
    strategy: ChunkStrategy,
    chunk_size: int = 500,
    overlap: int = 75,
) -> list[DocumentChunk]:
    """Chunk extracted sections by fixed word windows or heading/paragraph boundaries."""
    if strategy not in ("fixed", "heading"):
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks: list[DocumentChunk] = []
    for section in sections:
        if not section.text.strip():
            continue
        pieces = (
            _fixed_text_chunks(section.text, chunk_size, overlap)
            if strategy == "fixed"
            else _heading_text_chunks(section.text, chunk_size, overlap)
        )
        for text in pieces:
            digest = hashlib.sha256(
                (
                    f"{section.source}\0{section.page}\0{section.section}\0"
                    f"{strategy}\0{len(chunks)}\0{text}"
                ).encode()
            ).hexdigest()[:20]
            chunks.append(
                DocumentChunk(
                    id=digest,
                    text=text,
                    source=section.source,
                    page=section.page,
                    section=section.section,
                    strategy=strategy,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    word_count=len(text.split()),
                )
            )
    return chunks


def ingest_directory(
    directory: str | Path = DEFAULT_MANUALS_PATH,
    *,
    strategy: ChunkStrategy,
    chunk_size: int = 500,
    overlap: int = 75,
    qdrant_path: str | Path = DEFAULT_QDRANT_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    collection_name: str = "carevoice_manuals",
) -> list[DocumentChunk]:
    """Parse PDFs, embed chunks, and replace the strategy-specific Qdrant collection."""
    manuals_path = Path(directory)
    if not manuals_path.is_dir():
        raise FileNotFoundError(f"Manual directory does not exist: {manuals_path}")
    pdf_paths = sorted(
        (
            path
            for path in manuals_path.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        ),
        key=lambda path: path.name.lower(),
    )
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF manuals found in {manuals_path}")

    sections = [section for pdf_path in pdf_paths for section in parse_pdf(pdf_path)]
    chunks = chunk_sections(
        sections,
        strategy=strategy,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    if not chunks:
        raise ValueError(f"No chunks could be created from PDFs in {manuals_path}")

    from qdrant_client import QdrantClient, models
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    vectors = model.encode([chunk.text for chunk in chunks], normalize_embeddings=True)
    db_path = Path(qdrant_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    collection = f"{collection_name}_{strategy}"
    client = QdrantClient(path=str(db_path))
    try:
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(
                size=len(vectors[0]),
                distance=models.Distance.COSINE,
            ),
        )
        client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(
                    id=index,
                    vector=vector.tolist(),
                    payload={"chunk_id": chunk.id, **chunk.metadata()},
                )
                for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )
    finally:
        client.close()
    return chunks
