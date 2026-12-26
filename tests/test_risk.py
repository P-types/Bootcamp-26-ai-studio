import pandas as pd
import pytest

from scripts.risk import LABELS_PATH, PAYMENTS_PATH, precision_at_k, score_payments


def test_scoring_flags_seeded_patterns_and_reports_top_ten_precision() -> None:
    payments = pd.read_csv(
        PAYMENTS_PATH,
        parse_dates=["invoice_date", "due_date", "payment_date"],
    )
    labels = pd.read_csv(LABELS_PATH)

    ranked = score_payments(payments, labels)
    by_id = ranked.set_index("payment_id")

    assert by_id.loc["VP-1002", "duplicate_invoice"]
    assert by_id.loc["VP-1003", "bank_change"]
    assert by_id.loc["VP-1010", "bank_change"]
    assert by_id.loc["VP-1006", "round_amount"]
    assert "reasons" in ranked
    assert {"VP-1002", "VP-1003", "VP-1010"} <= set(ranked.head(10)["payment_id"])
    assert precision_at_k(ranked, 10) == pytest.approx(0.30)


def test_scoring_rejects_unmatched_ground_truth_ids() -> None:
    payments = pd.read_csv(PAYMENTS_PATH)
    labels = pd.read_csv(LABELS_PATH).iloc[:-1]

    with pytest.raises(ValueError, match="must match exactly"):
        score_payments(payments, labels)


def test_ground_truth_labels_do_not_change_risk_scores() -> None:
    payments = pd.read_csv(PAYMENTS_PATH)
    labels = pd.read_csv(LABELS_PATH)
    relabeled = labels.assign(is_fraud=1 - labels["is_fraud"])

    expected = score_payments(payments, labels).set_index("payment_id")["risk_score"]
    actual = score_payments(payments, relabeled).set_index("payment_id")["risk_score"]

    pd.testing.assert_series_equal(actual, expected, check_names=False)


def test_precision_at_k_rejects_zero() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        precision_at_k(pd.DataFrame({"is_fraud": [1]}), 0)
