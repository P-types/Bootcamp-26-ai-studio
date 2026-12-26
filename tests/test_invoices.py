import csv
import json
from pathlib import Path

import pytest

from opspilot.invoices import (
    InvoiceExtraction,
    extract_document,
    process_documents,
    score_confidence,
    validate_invoice,
)


CONFIDENCE_FIELDS = (
    "invoice_number",
    "supplier_name",
    "invoice_date",
    "supplier_gstin",
    "buyer_gstin",
    "place_of_supply",
    "line_items",
    "subtotal",
    "cgst",
    "sgst",
    "igst",
    "total",
)


def invoice(**updates) -> InvoiceExtraction:
    values = {
        "invoice_number": "INV-001",
        "supplier_name": "Synthetic Supplies",
        "invoice_date": "2026-12-09",
        "supplier_gstin": "29ABCDE1234F1Z5",
        "buyer_gstin": "29XYZDE1234F1Z5",
        "place_of_supply": "Karnataka",
        "tax_type": "intra_state",
        "line_items": [
            {
                "description": "Equipment",
                "quantity": 2,
                "unit_price": 100,
                "taxable_value": 200,
                "gst_rate": 18,
            }
        ],
        "subtotal": 200,
        "cgst": 18,
        "sgst": 18,
        "igst": 0,
        "total": 236,
        "field_confidence": {field: 0.99 for field in CONFIDENCE_FIELDS},
    }
    values.update(updates)
    return InvoiceExtraction.model_validate(values)


def test_validates_intra_and_inter_state_gst() -> None:
    intra = invoice()
    inter = invoice(
        tax_type="inter_state",
        cgst=0,
        sgst=0,
        igst=36,
    )

    assert validate_invoice(intra) == []
    assert validate_invoice(inter) == []


def test_detects_gst_and_grand_total_errors() -> None:
    invalid = invoice(cgst=17)

    errors = validate_invoice(invalid)

    assert any("CGST" in error for error in errors)
    assert any("grand total" in error for error in errors)
    assert score_confidence(invalid, errors) < score_confidence(invalid, [])


def test_detects_line_extension_mismatch() -> None:
    invalid = invoice(
        line_items=[
            {
                "description": "Equipment",
                "quantity": 2,
                "unit_price": 100,
                "taxable_value": 201,
                "gst_rate": 18,
            }
        ]
    )

    assert any("quantity × unit_price" in error for error in validate_invoice(invalid))


def test_invalid_totals_are_routed_even_when_model_confidence_is_high(tmp_path: Path) -> None:
    source = tmp_path / "invoice.png"
    source.write_bytes(b"")
    result = process_documents(
        [source],
        tmp_path / "output",
        lambda _: invoice(total=230),
    )

    assert len(result) == 1
    assert result[0]["validation_errors"]
    saved = json.loads((tmp_path / "output" / "invoice.json").read_text())
    assert saved["confidence_score"] > 0.85
    assert json.loads((tmp_path / "output" / "approval_queue.json").read_text()) == result


def test_low_field_confidence_routes_valid_invoice(tmp_path: Path) -> None:
    source = tmp_path / "invoice.jpg"
    source.write_bytes(b"")
    low_confidence = invoice(
        field_confidence={
            "invoice_number": 0.2,
            "supplier_name": 0.2,
        }
    )

    queue = process_documents([source], tmp_path / "out", lambda _: low_confidence)

    assert queue[0]["confidence_score"] < 0.85
    assert queue[0]["validation_errors"] == []


def test_accuracy_csv_compares_extraction_to_labeled_truth(tmp_path: Path) -> None:
    source = tmp_path / "invoice.pdf"
    truth = tmp_path / "truth.csv"
    truth.write_text(
        "filename,invoice_number,supplier_name,total\n"
        "invoice.pdf,INV-001,Synthetic Supplies,236.00\n",
        encoding="utf-8",
    )

    process_documents(
        [source],
        tmp_path / "out",
        lambda _: invoice(),
        ground_truth_path=truth,
    )

    with (tmp_path / "out" / "accuracy.csv").open(newline="") as file:
        rows = {row["field"]: row for row in csv.DictReader(file)}
    assert rows["invoice_number"]["accuracy"] == "1.0000"
    assert rows["total"]["correct"] == "1"
    assert rows["supplier_gstin"]["total"] == "0"


def test_pdf_is_sent_as_document_to_vision_model(tmp_path: Path) -> None:
    pdf = tmp_path / "invoice.pdf"
    pdf.write_bytes(b"pdf bytes")
    response_json = invoice().model_dump_json()

    class Messages:
        def create(self, **kwargs):
            self.kwargs = kwargs
            return type(
                "Response",
                (),
                {"content": [type("Block", (), {"type": "text", "text": response_json})()]},
            )()

    class Client:
        messages = Messages()

    client = Client()
    extracted = extract_document(pdf, client, "claude-test")
    content = client.messages.kwargs["messages"][0]["content"]

    assert extracted.invoice_number == "INV-001"
    assert content[0]["type"] == "document"
    assert content[0]["source"]["media_type"] == "application/pdf"


@pytest.mark.parametrize("bad_threshold", [-0.1, 1.1])
def test_rejects_invalid_confidence_threshold(tmp_path: Path, bad_threshold: float) -> None:
    with pytest.raises(ValueError, match="confidence_threshold"):
        process_documents([], tmp_path, lambda _: invoice(), confidence_threshold=bad_threshold)


def test_schema_rejects_out_of_range_field_confidence() -> None:
    with pytest.raises(ValueError, match="field confidence"):
        invoice(field_confidence={"invoice_number": 1.1})
