import json
from pathlib import Path

import pytest

from carevoice.ingestion_eval import hit_rate_at_k, load_relevant_pages


def test_hit_rate_matches_any_relevant_page_in_top_k() -> None:
    rate = hit_rate_at_k(
        [{("policy.pdf", 2)}, {("guide.pdf", 5)}],
        [[("policy.pdf", 1), ("policy.pdf", 2)], [("guide.pdf", 1)]],
    )

    assert rate == 0.5


def test_load_relevant_pages_requires_a_label_for_each_question(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    path.write_text(
        json.dumps(
            [
                {
                    "question": "Question one",
                    "relevant_pages": [{"source": "policy.pdf", "page": 2}],
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing relevance labels"):
        load_relevant_pages(path, ["Question one", "Question two"])
