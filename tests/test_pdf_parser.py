from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from kh.errors import PDFExtractionError
from kh.pdf_parser import (
    _year_from_metadata,
    clean_doi,
    detect_sections,
    extract_pdf,
    split_references,
)


def test_extract_pdf_metadata_sections_and_references(paper_a: Path):
    paper = extract_pdf(paper_a)
    assert paper.title == "Graph Attention for Molecule Property Prediction"
    assert paper.authors == ["Alice Zhang", "Bob Li"]
    assert paper.year == 2024
    assert paper.doi is None  # the DOI in the reference list belongs to the cited paper
    assert paper.page_count >= 1
    assert "We propose MolGAT" in paper.abstract
    names = {section.name for section in paper.sections}
    assert {"abstract", "introduction", "method", "experiments", "conclusion"}.issubset(names)
    assert any(section.name == "references" for section in paper.sections)
    assert len(paper.references) == 2
    joined = "\n".join(paper.references)
    assert "Sparse Attention for Climate Time Series" in joined


def test_doi_is_extracted_and_cleaned(paper_b: Path):
    paper = extract_pdf(paper_b)
    assert paper.doi == "10.1234/climate.2023"
    assert paper.authors == ["Carol Wang", "Dan Zhao"]


def test_detect_sections_handles_numbering_and_chinese():
    text = (
        "摘要\n本文研究图像去噪。\n\n"
        "1 引言\n问题很重要。\n\n"
        "2 方法\n使用卷积网络。\n\n"
        "3 实验\n在两个数据集上评估。\n\n"
        "参考文献\n[1] 某论文.\n"
    )
    sections = detect_sections(text)
    assert [section.name for section in sections] == [
        "abstract",
        "introduction",
        "method",
        "experiments",
        "references",
    ]
    assert "卷积网络" in next(section.text for section in sections if section.name == "method")


def test_split_references_supports_numbered_entries():
    text = (
        "[1] First paper. 2020.\n"
        "  continuation line\n"
        "[2] Second paper. 2021.\n"
    )
    entries = split_references(text)
    assert len(entries) == 2
    assert entries[0].startswith("First paper")
    assert "continuation line" in entries[0]
    assert entries[1].startswith("Second paper")


def test_clean_doi_removes_trailing_punctuation():
    assert clean_doi("doi: 10.1000/xyz.2024.") == "10.1000/xyz.2024"
    assert clean_doi("no doi here") is None


def test_pdf_date_year_parsing():
    assert _year_from_metadata("D:20240101000000Z") == 2024
    assert _year_from_metadata("D:19991231235959Z") == 1999


def test_scanned_pdf_without_text_is_rejected(tmp_path: Path):
    path = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(path)
    doc.close()
    with pytest.raises(PDFExtractionError, match="OCR|文本"):
        extract_pdf(path)
