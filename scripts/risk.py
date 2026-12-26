from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
PAYMENTS_PATH = ROOT / "vendor_payments.csv"
LABELS_PATH = ROOT / "data" / "vendor_payment_risk_labels.csv"
OUTPUT_PATH = ROOT / "vendor_payment_risk_scores.csv"
TOP_K = 10

PAYMENT_COLUMNS = {
    "payment_id",
    "vendor_id",
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "due_date",
    "payment_date",
    "amount",
    "payment_status",
}
LABEL_COLUMNS = {"payment_id", "bank_account", "is_fraud"}


def score_payments(payments: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    missing_payment_columns = PAYMENT_COLUMNS - set(payments.columns)
    missing_label_columns = LABEL_COLUMNS - set(labels.columns)
    if missing_payment_columns:
        raise ValueError(f"Payments missing columns: {sorted(missing_payment_columns)}")
    if missing_label_columns:
        raise ValueError(f"Labels missing columns: {sorted(missing_label_columns)}")
    if payments["payment_id"].duplicated().any() or labels["payment_id"].duplicated().any():
        raise ValueError("payment_id must be unique in payments and labels")
    if not labels["is_fraud"].isin([0, 1]).all():
        raise ValueError("is_fraud labels must be 0 or 1")

    payment_ids = set(payments["payment_id"])
    label_ids = set(labels["payment_id"])
    if payment_ids != label_ids:
        raise ValueError("Payment and label payment_id values must match exactly")
    if len(payments) < 2:
        raise ValueError("At least two payments are required for Isolation Forest")

    scored = payments.merge(labels, on="payment_id", validate="one_to_one")
    scored["invoice_date"] = pd.to_datetime(scored["invoice_date"], errors="raise")
    scored["due_date"] = pd.to_datetime(scored["due_date"], errors="raise")
    scored["payment_date"] = pd.to_datetime(scored["payment_date"], errors="coerce")
    scored["amount"] = pd.to_numeric(scored["amount"], errors="raise")

    scored["duplicate_invoice"] = scored.duplicated(
        ["vendor_id", "invoice_number"], keep="first"
    )
    ordered = scored.sort_values(["vendor_id", "invoice_date", "payment_id"])
    previous_account = ordered.groupby("vendor_id")["bank_account"].shift()
    ordered["bank_change"] = (
        previous_account.notna() & ordered["bank_account"].ne(previous_account)
    )
    scored["bank_change"] = ordered["bank_change"].reindex(scored.index).fillna(False)
    scored["round_amount"] = scored["amount"].mod(1000).eq(0)

    invoice_to_due = (scored["due_date"] - scored["invoice_date"]).dt.days
    days_to_payment = (scored["payment_date"] - scored["invoice_date"]).dt.days
    pending = scored["payment_date"].isna()
    days_to_payment = days_to_payment.fillna(days_to_payment.median())
    features = pd.DataFrame(
        {
            "amount": scored["amount"],
            "invoice_to_due_days": invoice_to_due,
            "days_to_payment": days_to_payment,
            "pending": pending.astype(int),
        }
    ).fillna(0)
    scaled_features = StandardScaler().fit_transform(features)
    model = IsolationForest(n_estimators=200, contamination="auto", random_state=42)
    model.fit(scaled_features)
    scored["anomaly_score"] = -model.score_samples(scaled_features)
    anomaly_rank = scored["anomaly_score"].rank(method="average", pct=True)

    scored["rule_score"] = (
        scored["duplicate_invoice"].astype(int) * 3
        + scored["bank_change"].astype(int) * 3
        + scored["round_amount"].astype(int)
    ) / 7
    scored["risk_score"] = 0.65 * scored["rule_score"] + 0.35 * anomaly_rank

    def explain(row: pd.Series) -> str:
        reasons: list[str] = []
        if row["duplicate_invoice"]:
            reasons.append("Duplicate vendor/invoice")
        if row["bank_change"]:
            reasons.append("Bank account changed")
        if row["round_amount"]:
            reasons.append("Round amount (multiple of $1,000)")
        if anomaly_rank.loc[row.name] >= 0.9:
            reasons.append("Isolation Forest outlier")
        return "; ".join(reasons) or "No rule hit; Isolation Forest score contributes"

    scored["reasons"] = scored.apply(explain, axis=1)
    return scored.sort_values(
        ["risk_score", "payment_id"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)


def precision_at_k(ranked: pd.DataFrame, k: int) -> float:
    if k < 1:
        raise ValueError("k must be at least 1")
    if "is_fraud" not in ranked.columns:
        raise ValueError("ranked results must include is_fraud labels")
    top = ranked.head(k)
    if top.empty:
        raise ValueError("ranked results must not be empty")
    return float(top["is_fraud"].eq(1).mean())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score synthetic vendor payments with rules and Isolation Forest."
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    payments = pd.read_csv(
        PAYMENTS_PATH,
        parse_dates=["invoice_date", "due_date", "payment_date"],
    )
    labels = pd.read_csv(LABELS_PATH)
    ranked = score_payments(payments, labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(args.output, index=False)

    print(f"Scored table: {args.output}")
    print(f"\nTop {TOP_K} payments:")
    columns = ["payment_id", "vendor_name", "amount", "risk_score", "reasons"]
    print(ranked[columns].head(TOP_K).to_string(index=False))
    hits = int(ranked.head(TOP_K)["is_fraud"].eq(1).sum())
    denominator = min(TOP_K, len(ranked))
    print(f"\nprecision@{TOP_K} = {hits / denominator:.2f} ({hits}/{denominator})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
