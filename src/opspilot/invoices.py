from __future__ import annotations

import argparse
import base64
import csv
import json
import os
from collections.abc import Callable, Iterable
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Literal

from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

CENT = Decimal("0.01")
TOLERANCE = Decimal("0.01")
CONFIDENCE_THRESHOLD = 0.85
ACCURACY_FIELDS = (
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
SUPPORTED_MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


class InvoiceLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field(min_length=1)
    quantity: Decimal = Field(gt=0)
    unit_price: Decimal = Field(ge=0)
    taxable_value: Decimal = Field(ge=0)
    gst_rate: Decimal = Field(ge=0, le=100)


class InvoiceExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invoice_number: str = Field(min_length=1)
    supplier_name: str = Field(min_length=1)
    invoice_date: date
    supplier_gstin: str | None
    buyer_gstin: str | None
    place_of_supply: str = Field(min_length=1)
    tax_type: Literal["intra_state", "inter_state"]
    line_items: list[InvoiceLine] = Field(min_length=1)
    subtotal: Decimal = Field(ge=0)
    cgst: Decimal = Field(ge=0)
    sgst: Decimal = Field(ge=0)
    igst: Decimal = Field(ge=0)
    total: Decimal = Field(ge=0)
    field_confidence: dict[str, float] = Field(default_factory=dict)

    @field_validator("field_confidence")
    @classmethod
    def confidence_values_are_bounded(cls, values: dict[str, float]) -> dict[str, float]:
        if any(not 0 <= score <= 1 for score in values.values()):
            raise ValueError("field confidence values must be between 0 and 1")
        return values


def _money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def validate_invoice(invoice: InvoiceExtraction) -> list[str]:
    """Return arithmetic inconsistencies without discarding the extracted values."""
    errors: list[str] = []
    for index, line in enumerate(invoice.line_items, start=1):
        line_total = _money(line.quantity * line.unit_price)
        if abs(line_total - line.taxable_value) > TOLERANCE:
            errors.append(
                f"line {index}: quantity × unit_price is {line_total}, "
                f"not taxable_value {line.taxable_value}"
            )

    taxable_total = sum((line.taxable_value for line in invoice.line_items), Decimal(0))
    if abs(taxable_total - invoice.subtotal) > TOLERANCE:
        errors.append(
            f"subtotal is {invoice.subtotal}, but line taxable values sum to {_money(taxable_total)}"
        )

    expected_cgst = Decimal(0)
    expected_sgst = Decimal(0)
    expected_igst = Decimal(0)
    for line in invoice.line_items:
        tax = _money(line.taxable_value * line.gst_rate / Decimal(100))
        if invoice.tax_type == "intra_state":
            half_tax = _money(tax / 2)
            expected_cgst += half_tax
            expected_sgst += tax - half_tax
        else:
            expected_igst += tax

    expected_cgst, expected_sgst, expected_igst = map(
        _money, (expected_cgst, expected_sgst, expected_igst)
    )
    for name, actual, expected in (
        ("CGST", invoice.cgst, expected_cgst),
        ("SGST", invoice.sgst, expected_sgst),
        ("IGST", invoice.igst, expected_igst),
    ):
        if abs(actual - expected) > TOLERANCE:
            errors.append(f"{name} is {actual}, expected {expected} from the GST rates")

    expected_total = _money(taxable_total + invoice.cgst + invoice.sgst + invoice.igst)
    if abs(invoice.total - expected_total) > TOLERANCE:
        errors.append(f"grand total is {invoice.total}, expected {expected_total}")
    return errors


def score_confidence(invoice: InvoiceExtraction, validation_errors: list[str]) -> float:
    """Blend the model's field estimates with arithmetic consistency."""
    field_scores = [
        min(1.0, max(0.0, invoice.field_confidence.get(field, 0.0)))
        for field in ACCURACY_FIELDS
    ]
    model_score = sum(field_scores) / len(ACCURACY_FIELDS)
    check_count = len(invoice.line_items) + 5
    consistency_score = max(0, check_count - len(validation_errors)) / check_count
    return round(0.6 * model_score + 0.4 * consistency_score, 4)


def _response_json(response: Any) -> dict[str, Any]:
    text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("Vision model returned invalid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("Vision model response must be a JSON object")
    return value


def extract_document(path: Path, client: Anthropic, model: str) -> InvoiceExtraction:
    media_type = SUPPORTED_MEDIA_TYPES.get(path.suffix.lower())
    if media_type is None:
        raise ValueError(f"Unsupported invoice file type: {path.suffix}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    source = {"type": "base64", "media_type": media_type, "data": encoded}
    if media_type == "application/pdf":
        content: list[dict[str, Any]] = [{"type": "document", "source": source}]
    else:
        content = [{"type": "image", "source": source}]

    response = client.messages.create(
        model=model,
        max_tokens=2048,
        messages=[
            {
                "role": "user",
                "content": [
                    *content,
                    {
                        "type": "text",
                        "text": (
                            "Extract this invoice as one JSON object. Include all keys required "
                            "by the schema: invoice_number, supplier_name, invoice_date, "
                            "supplier_gstin, buyer_gstin, place_of_supply, tax_type "
                            "(intra_state or inter_state), line_items (description, quantity, "
                            "unit_price, taxable_value, gst_rate), subtotal, cgst, sgst, igst, "
                            "total, and field_confidence. Use ISO-8601 for invoice_date, "
                            "numeric values for amounts and "
                            "rates, null for absent GSTINs, and a 0-1 confidence for each field. "
                            "Do not calculate or repair values absent from the invoice."
                        ),
                    },
                ],
            }
        ],
    )
    return InvoiceExtraction.model_validate(_response_json(response))


def _canonical(value: Any) -> str:
    if isinstance(value, Decimal):
        return str(_money(value))
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    if isinstance(value, list):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return "" if value is None else str(value).strip().casefold()


def write_accuracy(
    output_path: Path,
    results: list[tuple[str, InvoiceExtraction]],
    ground_truth_path: Path | None,
) -> None:
    ground_truth: dict[str, dict[str, str]] = {}
    if ground_truth_path is not None:
        with ground_truth_path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames or "filename" not in reader.fieldnames:
                raise ValueError("Ground-truth CSV must include a filename column")
            ground_truth = {row["filename"]: row for row in reader}

    rows = []
    for field in ACCURACY_FIELDS:
        correct = total = 0
        for filename, invoice in results:
            expected = ground_truth.get(filename)
            if expected is None or field not in expected:
                continue
            actual = getattr(invoice, field)
            total += 1
            if field == "line_items":
                try:
                    expected_lines = json.loads(expected[field])
                    correct += actual == [
                        InvoiceLine.model_validate(line) for line in expected_lines
                    ]
                except (json.JSONDecodeError, TypeError, ValidationError) as exc:
                    raise ValueError(
                        f"Invalid line_items ground truth for {filename}"
                    ) from exc
            elif field in {"subtotal", "cgst", "sgst", "igst", "total"}:
                try:
                    correct += _money(Decimal(str(actual))) == _money(Decimal(expected[field]))
                except InvalidOperation as exc:
                    raise ValueError(
                        f"Invalid numeric ground truth for {filename}:{field}"
                    ) from exc
            else:
                correct += _canonical(actual) == _canonical(expected[field])
        rows.append(
            {
                "field": field,
                "correct": correct,
                "total": total,
                "accuracy": f"{correct / total:.4f}" if total else "",
            }
        )

    with output_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=("field", "correct", "total", "accuracy"))
        writer.writeheader()
        writer.writerows(rows)


def process_documents(
    paths: Iterable[Path],
    output_dir: Path,
    extractor: Callable[[Path], InvoiceExtraction],
    *,
    ground_truth_path: Path | None = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> list[dict[str, Any]]:
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0 and 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, InvoiceExtraction]] = []
    approval_queue: list[dict[str, Any]] = []
    for path in paths:
        invoice = extractor(path)
        errors = validate_invoice(invoice)
        confidence = score_confidence(invoice, errors)
        result = invoice.model_dump(mode="json")
        result.update(
            {
                "source_file": path.name,
                "confidence_score": confidence,
                "validation_errors": errors,
            }
        )
        (output_dir / f"{path.stem}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        results.append((path.name, invoice))
        if confidence < confidence_threshold or errors:
            approval_queue.append(
                {
                    "source_file": path.name,
                    "invoice_number": invoice.invoice_number,
                    "confidence_score": confidence,
                    "validation_errors": errors,
                }
            )

    (output_dir / "approval_queue.json").write_text(
        json.dumps(approval_queue, indent=2), encoding="utf-8"
    )
    write_accuracy(output_dir / "accuracy.csv", results, ground_truth_path)
    return approval_queue


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract invoice fields from PDFs/images and validate GST arithmetic."
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing invoice PDFs/images")
    parser.add_argument("--output-dir", type=Path, default=Path("output/invoices"))
    parser.add_argument("--ground-truth", type=Path, help="CSV with filename and labeled fields")
    parser.add_argument("--confidence-threshold", type=float, default=CONFIDENCE_THRESHOLD)
    args = parser.parse_args()
    load_dotenv()

    files = (
        sorted(
            path
            for path in args.input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_MEDIA_TYPES
        )
        if args.input_dir.is_dir()
        else []
    )
    if not files:
        parser.error(f"No supported invoice PDFs/images found in {args.input_dir}")
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key or api_key == "replace-me":
        parser.error("Set ANTHROPIC_API_KEY to run invoice vision extraction")
    if args.ground_truth is not None and not args.ground_truth.is_file():
        parser.error(f"Ground-truth CSV does not exist: {args.ground_truth}")

    client = Anthropic(api_key=api_key)
    model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
    try:
        queue = process_documents(
            files,
            args.output_dir,
            lambda path: extract_document(path, client, model),
            ground_truth_path=args.ground_truth,
            confidence_threshold=args.confidence_threshold,
        )
    except (OSError, ValueError, ValidationError) as exc:
        parser.exit(2, f"Invoice extraction failed: {exc}\n")
    print(f"Processed {len(files)} invoices; {len(queue)} routed for approval.")
    print(f"Results: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
