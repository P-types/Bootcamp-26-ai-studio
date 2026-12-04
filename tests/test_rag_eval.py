import csv

import pytest

from carevoice.search import load_faqs
from carevoice.rag_eval import (
    EvalCase,
    GoldenCase,
    _write_report,
    load_golden_set,
    validate_golden_set,
)


def test_golden_set_has_30_source_matched_faqs() -> None:
    cases = load_golden_set()

    assert len(cases) == 30
    validate_golden_set(cases, load_faqs())


def test_load_golden_set_rejects_wrong_row_count(tmp_path) -> None:
    path = tmp_path / "golden.csv"
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["question", "reference", "source_id"])
        writer.writeheader()
        writer.writerow(
            {"question": "Question?", "reference": "Answer.", "source_id": "faq-001"}
        )

    with pytest.raises(ValueError, match="exactly 30"):
        load_golden_set(path)


def test_validate_golden_set_rejects_mismatched_reference() -> None:
    with pytest.raises(ValueError, match="does not match FAQ source"):
        validate_golden_set(
            [GoldenCase("How do I reset my password?", "Wrong answer.", "faq-001")],
            load_faqs(),
        )


def test_report_identifies_lowest_mean_metric(tmp_path) -> None:
    report = tmp_path / "eval_report.md"
    case = EvalCase(
        golden=GoldenCase("Question?", "Reference.", "faq-001"),
        response="Answer.",
        contexts=["Context."],
        faithfulness=0.9,
        answer_relevancy=0.6,
        context_precision=0.8,
    )

    weakest = _write_report(report, [case], traced=False, model="test/model")

    assert weakest == "Answer relevancy"
    assert "**Weakest metric:** Answer relevancy (0.600)." in report.read_text()
