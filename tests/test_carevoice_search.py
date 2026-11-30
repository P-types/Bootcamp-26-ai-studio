import json
from pathlib import Path

import pytest

from carevoice.search import (
    DEFAULT_FAQ_PATH,
    DEFAULT_QUERY_PATH,
    SearchResult,
    EvaluationQuery,
    hit_rate_at_k,
    load_faqs,
    load_test_queries,
)


def test_faqs_and_test_queries_match_expected_dataset_shape() -> None:
    faqs = load_faqs()
    queries = load_test_queries()

    assert len(faqs) == 50
    assert len({faq.id for faq in faqs}) == 50
    assert len(queries) == 10
    assert {query.expected_answer_id for query in queries} <= {faq.id for faq in faqs}


def test_hit_rate_at_k_counts_expected_ids_in_top_k() -> None:
    queries = [
        EvaluationQuery("question one", "faq-001"),
        EvaluationQuery("question two", "faq-002"),
        EvaluationQuery("question three", "faq-003"),
    ]
    ranked = [
        [
            SearchResult("faq-010", "", "", 0.9),
            SearchResult("faq-001", "", "", 0.8),
        ],
        [SearchResult("faq-020", "", "", 0.9)],
        [
            SearchResult("faq-030", "", "", 0.9),
            SearchResult("faq-031", "", "", 0.8),
            SearchResult("faq-003", "", "", 0.7),
        ],
    ]

    assert hit_rate_at_k(queries, ranked, k=3) == pytest.approx(2 / 3)
    assert hit_rate_at_k(queries, ranked, k=2) == pytest.approx(1 / 3)


def test_load_faqs_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "faqs.json"
    records = [
        {"id": "faq-001", "question": "First", "answer": "Answer one"},
        {"id": "faq-001", "question": "Second", "answer": "Answer two"},
    ]
    path.write_text(json.dumps(records), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate FAQ id"):
        load_faqs(path)


def test_default_data_paths_exist() -> None:
    assert DEFAULT_FAQ_PATH.is_file()
    assert DEFAULT_QUERY_PATH.is_file()
