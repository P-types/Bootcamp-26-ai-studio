from pathlib import Path

import pytest

from carevoice.ingestion import SectionText, chunk_sections, parse_pdf


def create_manual(path: Path) -> None:
    import pymupdf

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Payment policy", fontsize=20)
    page.insert_text((72, 100), "Invoices are reviewed within five business days.")

    for y in (140, 165, 190):
        page.draw_line((72, y), (300, y))
    for x in (72, 190, 300):
        page.draw_line((x, 140), (x, 190))
    page.insert_text((78, 157), "Status")
    page.insert_text((196, 157), "Review time")
    page.insert_text((78, 182), "Open")
    page.insert_text((196, 182), "Five days")
    document.save(path)
    document.close()


def test_parse_pdf_extracts_headings_text_tables_and_page(tmp_path: Path) -> None:
    path = tmp_path / "policy.pdf"
    create_manual(path)

    sections = parse_pdf(path)

    assert any(section.section == "Payment policy" for section in sections)
    assert any("Invoices are reviewed" in section.text for section in sections)
    table_sections = [section for section in sections if section.section == "Tables"]
    assert table_sections
    assert "Review time" in table_sections[0].text
    assert all(section.source == "policy.pdf" and section.page == 1 for section in sections)


def test_fixed_chunking_preserves_overlap_and_metadata() -> None:
    sections = [
        SectionText(
            source="manual.pdf",
            page=2,
            section="Claims",
            text="one two three four five six seven eight",
        )
    ]

    chunks = chunk_sections(sections, strategy="fixed", chunk_size=5, overlap=2)

    assert [chunk.text for chunk in chunks] == [
        "one two three four five",
        "four five six seven eight",
    ]
    assert chunks[0].metadata()["source"] == "manual.pdf"
    assert chunks[0].metadata()["page"] == 2
    assert chunks[0].metadata()["section"] == "Claims"
    assert chunks[0].metadata()["chunk_size"] == 5
    assert chunks[0].metadata()["overlap"] == 2
    assert chunks[0].id != chunks[1].id


def test_heading_strategy_keeps_paragraph_boundaries_and_splits_large_paragraphs() -> None:
    sections = [
        SectionText(
            source="manual.pdf",
            page=1,
            section="Returns",
            text="first paragraph\n\nsecond paragraph\n\none two three four five six",
        )
    ]

    chunks = chunk_sections(sections, strategy="heading", chunk_size=4, overlap=1)

    assert [chunk.text for chunk in chunks] == [
        "first paragraph\n\nsecond paragraph",
        "one two three four",
        "four five six",
    ]


def test_chunking_rejects_invalid_size_and_overlap() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_sections([], strategy="fixed", chunk_size=4, overlap=4)


def test_parse_pdf_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_pdf(tmp_path / "missing.pdf")
