from __future__ import annotations

import textwrap
from pathlib import Path

import pymupdf
import pytest

from kh.config import Settings, load_settings
from kh.library import Library


def write_config(
    root: Path,
    *,
    provider: str = "mock",
    embedding_provider: str = "hashing",
    language: str = "zh",
    allow_remote_llm: bool = False,
    allow_remote_embedding: bool = False,
    llm_base_url: str = "https://api.example.com/v1",
    embedding_base_url: str = "https://api.example.com/v1",
    use_faiss: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "taxonomy.toml").write_text(
        'labels = ["机器学习", "自然语言处理", "计算机视觉", "其他"]\n', encoding="utf-8"
    )
    config = f"""
[app]
data_dir = "data"
language = "{language}"
taxonomy_file = "taxonomy.toml"

[chunking]
target_chars = 700
overlap_chars = 80
min_chars = 60
index_full_text = true

[llm]
provider = "{provider}"
base_url = "{llm_base_url}"
model = "test-model"
temperature = 0.0
max_output_tokens = 2000
timeout_seconds = 30
max_retries = 0
json_retries = 0
max_input_chars = 8000
on_error = "fallback"

[embedding]
provider = "{embedding_provider}"
base_url = "{embedding_base_url}"
model = "test-embed"
batch_size = 8
timeout_seconds = 30
max_retries = 0
dimension = 128

[privacy]
allow_remote_llm = {str(allow_remote_llm).lower()}
allow_remote_embedding = {str(allow_remote_embedding).lower()}
trusted_hosts = []

[retrieval]
use_faiss = {str(use_faiss).lower()}
keyword_limit = 20
semantic_limit = 20
result_limit = 5
rrf_k = 60
keyword_weight = 1.0
semantic_weight = 1.0
""".strip()
    path = root / "config.toml"
    path.write_text(config, encoding="utf-8")
    return path


@pytest.fixture
def offline_settings(tmp_path: Path) -> Settings:
    path = write_config(tmp_path)
    return load_settings(path, cwd=tmp_path)


@pytest.fixture
def offline_library(offline_settings: Settings) -> Library:
    return Library(offline_settings)


def make_pdf(
    path: Path,
    *,
    title: str,
    authors: str,
    year: int,
    abstract: str,
    sections: list[tuple[str, str]],
    references: list[str] | None = None,
    doi: str | None = None,
) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y = 56

    def add_line(text: str, fontsize: float = 9.5, gap: float = 13) -> None:
        nonlocal page, y
        for wrapped in textwrap.wrap(text, width=100) or [""]:
            if y > 742:
                page = doc.new_page(width=612, height=792)
                y = 56
            page.insert_text((50, y), wrapped, fontsize=fontsize)
            y += gap

    add_line(title, fontsize=15, gap=22)
    add_line(authors)
    add_line(str(year))
    if doi:
        add_line(f"DOI: {doi}")
    add_line("")
    add_line("Abstract", fontsize=11, gap=16)
    add_line(abstract)
    add_line("")
    for heading, body in sections:
        add_line(heading, fontsize=11, gap=16)
        add_line(body)
        add_line("")
    if references:
        add_line("References", fontsize=11, gap=16)
        for index, reference in enumerate(references, start=1):
            add_line(f"[{index}] {reference}")

    doc.set_metadata(
        {
            "title": title,
            "author": authors,
            "creationDate": f"D:{year}0101000000Z",
        }
    )
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def paper_a(tmp_path: Path) -> Path:
    return make_pdf(
        tmp_path / "molgat.pdf",
        title="Graph Attention for Molecule Property Prediction",
        authors="Alice Zhang and Bob Li",
        year=2024,
        abstract=(
            "Graph neural networks often ignore edge-level attention when predicting molecular "
            "properties. We propose MolGAT, an edge-aware graph attention model that improves "
            "property prediction under limited labels."
        ),
        sections=[
            (
                "1 Introduction",
                (
                    "Molecular property prediction is central to drug discovery. However, existing "
                    "message-passing models treat all bonds equally, leaving an important research gap."
                ),
            ),
            (
                "2 Method",
                (
                    "We introduce MolGAT, which combines edge-aware attention with a sparsity gate. "
                    "The model is trained with an auxiliary contrastive objective."
                ),
            ),
            (
                "3 Experiments",
                (
                    "We evaluate on MoleculeNet and QM9 using RMSE and ROC-AUC. MolGAT improves RMSE "
                    "by seven percent over the baseline."
                ),
            ),
            (
                "4 Conclusion",
                (
                    "The method is effective, but its main limitation is the cost of attention over "
                    "large graphs. Future work will study scalable training."
                ),
            ),
        ],
        references=[
            "Sparse Attention for Climate Time Series. Journal of Climate AI, 2023. doi:10.1000/climate.2023",
            "Another Unrelated Paper on Protein Dynamics. Nature Methods, 2021.",
        ],
    )


@pytest.fixture
def paper_b(tmp_path: Path) -> Path:
    return make_pdf(
        tmp_path / "sparse.pdf",
        title="Sparse Attention for Climate Time Series",
        authors="Carol Wang; Dan Zhao",
        year=2023,
        abstract=(
            "Sparse attention can make long-horizon climate forecasting more efficient by "
            "reducing the quadratic cost of dense temporal attention."
        ),
        sections=[
            (
                "1 Introduction",
                "Climate time-series prediction faces high-dimensional inputs and long dependencies.",
            ),
            (
                "2 Method",
                "We design a sparse attention architecture for time-series forecasting.",
            ),
            (
                "3 Experiments",
                "We compare against dense attention on two climate datasets and report MSE.",
            ),
            (
                "4 Conclusion",
                (
                    "The approach improves efficiency but is limited by data availability. Future work "
                    "includes transfer learning."
                ),
            ),
        ],
        references=["An Earlier Dense Attention Study. arXiv, 2020."],
        doi="10.1234/climate.2023",
    )


@pytest.fixture
def ingested_library(offline_library: Library, paper_a: Path, paper_b: Path):
    first = offline_library.add_pdf(paper_a)
    second = offline_library.add_pdf(paper_b)
    assert first.status == "created"
    assert second.status == "created"
    return offline_library
