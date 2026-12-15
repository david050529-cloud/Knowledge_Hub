"""Create a small SYNTHETIC demo library for trying the UI without an LLM.

Run from the project root:

    python scripts/create_demo.py
    $env:KH_CONFIG = "config.demo.toml"
    kh web
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import pymupdf

from kh.config import load_settings
from kh.library import Library

DEMO_CONFIG = "config.demo.toml"


def write_pdf(
    path: Path,
    *,
    title: str,
    authors: str,
    year: int,
    abstract: str,
    sections: list[tuple[str, str]],
    references: list[str],
) -> None:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    y = 56

    def line(text: str, size: float = 9.5, gap: float = 13) -> None:
        nonlocal page, y
        for wrapped in textwrap.wrap(text, width=100) or [""]:
            if y > 742:
                page = document.new_page(width=612, height=792)
                y = 56
            page.insert_text((50, y), wrapped, fontsize=size)
            y += gap

    line(title, size=15, gap=22)
    line(authors)
    line(str(year))
    line("SYNTHETIC DEMO DOCUMENT — not a real publication.", size=8.5)
    line("")
    line("Abstract", size=11, gap=16)
    line(abstract)
    line("")
    for heading, body in sections:
        line(heading, size=11, gap=16)
        line(body)
        line("")
    line("References", size=11, gap=16)
    for index, reference in enumerate(references, start=1):
        line(f"[{index}] {reference}")
    document.set_metadata(
        {
            "title": title,
            "author": authors,
            "creationDate": f"D:{year}0101000000Z",
        }
    )
    document.save(path)
    document.close()


def create_demo_library(config_path: Path, output_dir: Path) -> None:
    settings = load_settings(config_path, cwd=config_path.parent)
    library = Library(settings)
    output_dir.mkdir(parents=True, exist_ok=True)

    papers = [
        {
            "filename": "demo_molgat.pdf",
            "title": "DEMO: Graph Attention for Molecule Property Prediction",
            "authors": "Demo Author A; Demo Author B",
            "year": 2024,
            "abstract": (
                "This synthetic demonstration paper describes a graph neural network with "
                "attention for molecular property prediction. It is not a real publication."
            ),
            "sections": [
                ("1 Introduction", "Synthetic background on molecular property prediction."),
                ("2 Method", "A graph attention model with an edge-aware sparsity gate."),
                ("3 Experiments", "Synthetic benchmark results on two molecular datasets."),
                ("4 Conclusion", "Synthetic conclusion. Limitations are noted for structure."),
            ],
            "references": [
                "DEMO: Sparse Attention for Climate Time Series. Demo Venue, 2023.",
            ],
        },
        {
            "filename": "demo_sparse.pdf",
            "title": "DEMO: Sparse Attention for Climate Time Series",
            "authors": "Demo Author C",
            "year": 2023,
            "abstract": (
                "This synthetic demonstration paper studies sparse attention for climate "
                "time-series forecasting. It is not a real publication."
            ),
            "sections": [
                ("1 Introduction", "Synthetic background on long-horizon climate forecasting."),
                ("2 Method", "Sparse attention with a local window and learned global tokens."),
                ("3 Experiments", "Synthetic MSE and efficiency results on climate data."),
                ("4 Conclusion", "Synthetic conclusion and future-work section."),
            ],
            "references": [
                "DEMO: A Survey of Sparse and Graph Attention. Demo Survey, 2022.",
            ],
        },
        {
            "filename": "demo_survey.pdf",
            "title": "DEMO: A Survey of Sparse and Graph Attention",
            "authors": "Demo Author D",
            "year": 2022,
            "abstract": (
                "This synthetic demonstration paper surveys sparse and graph attention. It is "
                "not a real publication and exists only to exercise the citation graph."
            ),
            "sections": [
                ("1 Introduction", "Synthetic introduction to attention mechanisms."),
                ("2 Method", "A synthetic taxonomy of sparse and graph attention variants."),
                ("3 Experiments", "No experiments; this is a synthetic survey."),
                ("4 Conclusion", "Synthetic concluding remarks."),
            ],
            "references": [
                "DEMO: Graph Attention for Molecule Property Prediction. Demo Venue, 2024.",
            ],
        },
    ]

    for item in papers:
        path = output_dir / item["filename"]
        write_pdf(
            path,
            title=item["title"],
            authors=item["authors"],
            year=item["year"],
            abstract=item["abstract"],
            sections=item["sections"],
            references=item["references"],
        )
        result = library.add_pdf(path, use_llm=True, use_embeddings=True)
        print(f"{result.status}: #{result.doc_id} {result.title}")
        for warning in result.warnings:
            print(f"  warning: {warning}")

    print(f"\nLibrary data: {settings.data_dir}")
    print("Launch UI (PowerShell):")
    print(f'  $env:KH_CONFIG = "{config_path.name}"')
    print("  kh web")


def main() -> int:
    parser = argparse.ArgumentParser(description="Create synthetic demo papers and ingest them")
    parser.add_argument("--config", default=DEMO_CONFIG, help="Demo config path")
    parser.add_argument("--out", default="demo_data/demo_pdfs", help="Directory for synthetic PDFs")
    args = parser.parse_args()
    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        print(f"Demo config not found: {config_path}")
        return 2
    create_demo_library(config_path, Path(args.out).expanduser().resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
