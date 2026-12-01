from __future__ import annotations

import json
from pathlib import Path


def load_relevant_pages(
    path: str | Path,
    questions: list[str],
) -> dict[str, set[tuple[str, int]]]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Relevance labels must be a JSON list")

    labels: dict[str, set[tuple[str, int]]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Relevance label at index {index} must be a JSON object")
        question = record.get("question")
        relevant_pages = record.get("relevant_pages")
        if not isinstance(question, str) or question not in questions:
            raise ValueError(f"Relevance label at index {index} has an unknown question")
        if question in labels:
            raise ValueError(f"Duplicate relevance labels for question: {question}")
        if not isinstance(relevant_pages, list) or not relevant_pages:
            raise ValueError(
                f"Relevance labels for question must include relevant_pages: {question}"
            )

        pages: set[tuple[str, int]] = set()
        for page in relevant_pages:
            if (
                not isinstance(page, dict)
                or not isinstance(page.get("source"), str)
                or not page["source"].strip()
                or type(page.get("page")) is not int
                or page["page"] < 1
            ):
                raise ValueError(
                    f"Each relevant page for {question!r} needs a non-empty source "
                    "and positive page"
                )
            pages.add((page["source"], page["page"]))
        labels[question] = pages

    missing = set(questions) - set(labels)
    if missing:
        raise ValueError(f"Missing relevance labels for {len(missing)} evaluation questions")
    return labels


def hit_rate_at_k(
    expected_pages: list[set[tuple[str, int]]],
    retrieved_pages: list[list[tuple[str, int]]],
) -> float:
    if not expected_pages:
        raise ValueError("At least one labeled evaluation question is required")
    if len(expected_pages) != len(retrieved_pages):
        raise ValueError("Each question must have one retrieved result list")
    hits = sum(
        bool(expected.intersection(retrieved))
        for expected, retrieved in zip(expected_pages, retrieved_pages, strict=True)
    )
    return hits / len(expected_pages)
