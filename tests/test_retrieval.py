from __future__ import annotations

import pytest

from kh.errors import RetrievalError
from kh.models import Chunk


def test_keyword_search_returns_paper_b_and_not_reference_only_matches(ingested_library):
    outcome = ingested_library.search(
        "Sparse Attention for Climate Time Series",
        mode="keyword",
        limit=5,
    )
    assert outcome.results
    assert outcome.results[0].title == "Sparse Attention for Climate Time Series"
    assert all(
        result.title != "Graph Attention for Molecule Property Prediction"
        for result in outcome.results
    )


def test_reference_text_is_not_in_keyword_index(ingested_library):
    outcome = ingested_library.search(
        "Another Unrelated Paper on Protein Dynamics",
        mode="keyword",
        limit=5,
    )
    assert outcome.results == []


def test_hybrid_search_prefers_climate_paper_for_climate_query(ingested_library):
    outcome = ingested_library.search(
        "sparse attention for climate time series forecasting",
        mode="hybrid",
        limit=5,
    )
    assert outcome.results
    assert outcome.results[0].title == "Sparse Attention for Climate Time Series"
    assert not outcome.warnings


def test_semantic_search_uses_hashed_vectors(ingested_library):
    outcome = ingested_library.search("climate forecasting with sparse attention", mode="semantic")
    assert outcome.results
    assert outcome.results[0].title == "Sparse Attention for Climate Time Series"
    assert outcome.results[0].sources["section"]


def test_chinese_keyword_search_supports_short_and_long_terms(offline_library):
    library = offline_library
    doc_id = library.db.insert_document(
        {
            "sha256": "chinese-doc",
            "title": "医学影像去噪研究",
            "authors": ["张三"],
            "year": 2024,
            "domain": "计算机视觉",
            "abstract": "本文研究医学影像去噪问题。",
            "summary_markdown": "# 医学影像去噪研究\n\n## 一句话总结\n本文使用卷积网络进行去噪。",
            "source_path": "pdfs/chinese-doc.pdf",
            "original_filename": "chinese-doc.pdf",
            "full_text": "本文使用卷积神经网络进行医学影像去噪。",
            "analysis_status": "heuristic",
            "embedding_status": "skipped",
            "language": "zh",
        }
    )
    library.db.replace_chunks(
        doc_id,
        [
            Chunk(
                chunk_index=0,
                section="method",
                text="本文使用卷积神经网络进行医学影像去噪，并在公开数据集上评估。",
                page_start=1,
                page_end=1,
            )
        ],
    )
    library.db.refresh_fts(doc_id, index_full_text=True)

    long_result = library.search("医学影像", mode="keyword", limit=5)
    assert long_result.results
    assert long_result.results[0].doc_id == doc_id

    short_result = library.search("去噪", mode="keyword", limit=5)
    assert short_result.results
    assert short_result.results[0].doc_id == doc_id


def test_empty_or_invalid_search_is_rejected(offline_library):
    with pytest.raises(RetrievalError):
        offline_library.search("   ", mode="keyword")
    with pytest.raises(RetrievalError):
        offline_library.search("test", mode="not-a-mode")
    with pytest.raises(RetrievalError):
        offline_library.search("test", mode="keyword", year_from=2024, year_to=2020)


def test_rebuild_fts_keeps_documents_searchable(ingested_library):
    library = ingested_library
    assert library.rebuild_fts() == 2
    outcome = library.search("molecule graph attention", mode="keyword", limit=5)
    assert outcome.results
    assert outcome.results[0].title == "Graph Attention for Molecule Property Prediction"
