from __future__ import annotations

import re

from kh.graph import graph_to_json, render_graph_html
from kh.library import discover_pdfs


def test_ingest_creates_files_chunks_and_vectors(ingested_library):
    library = ingested_library
    stats = library.stats()
    assert stats["documents"] == 2
    assert stats["chunks"] >= 4
    assert stats["internal_citations"] == 1
    assert stats["references"] == 3
    docs = library.list_documents()
    assert {doc["analysis_status"] for doc in docs} == {"heuristic"}
    for doc in docs:
        assert (library.settings.pdf_dir / f"{doc['sha256']}.pdf").exists()
        assert (library.settings.data_dir / doc["summary_path"]).exists()
        assert doc["embedding_status"] == "ok"
        assert len(library.db.get_chunks(doc["id"])) > 0


def test_duplicate_pdf_is_skipped(ingested_library, paper_a):
    result = ingested_library.add_pdf(paper_a)
    assert result.status == "skipped"
    assert ingested_library.stats()["documents"] == 2


def test_reference_resolution_links_paper_a_to_paper_b(ingested_library):
    references = ingested_library.db.references_for(1)
    assert references[0]["target_doc_id"] == 2
    assert references[0]["resolved_by"] == "title"
    unresolved = ingested_library.db.unresolved_references()
    assert len(unresolved) == 2


def test_add_pdf_bytes_and_discover(tmp_path, offline_library, paper_b):
    content = paper_b.read_bytes()
    result = offline_library.add_pdf_bytes(content, "uploaded.pdf")
    assert result.status == "created"
    assert result.doc_id is not None

    discovered = discover_pdfs([paper_b.parent])
    assert paper_b.resolve() in discovered
    nested = tmp_path / "nested"
    nested.mkdir()
    assert discover_pdfs([nested]) == []


def test_graph_contains_documents_and_citation_edge(ingested_library):
    graph = ingested_library.graph()
    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 1
    data = graph_to_json(graph)
    assert data["stats"]["internal_citations"] == 1
    assert data["edges"][0]["kind"] == "citation"


def test_graph_html_is_self_contained(ingested_library):
    html = render_graph_html(ingested_library.graph())
    assert "vis-network" in html
    assert "Graph Attention for Molecule Property Prediction" in html
    # No external script/link resources should be required to render the graph.
    assert re.search(
        r'<(?:script|link)[^>]*(?:src|href)="https?://[^"]+"', html, re.IGNORECASE
    ) is None
    assert "bootstrap" not in html.lower()


def test_reanalyze_and_reembed_keep_indexes_consistent(ingested_library):
    library = ingested_library
    result = library.reanalyze(1, use_llm=True, use_embeddings=True)
    assert result.status == "updated"
    assert result.analysis_status in {"heuristic", "llm"}
    assert result.embedding_status == "ok"
    assert library.db.embedding_signature("hashing-128")[0] == library.stats()["chunks"]

    reembed = library.reembed_all()
    assert reembed["model"] == "hashing-128"
    assert reembed["documents"] == 2
    assert reembed["failed"] == 0


def test_external_nodes_are_optional(ingested_library):
    internal = ingested_library.graph(include_external=False)
    external = ingested_library.graph(include_external=True)
    assert external.number_of_nodes() >= internal.number_of_nodes()
    assert any(data.get("kind") == "external" for _, data in external.nodes(data=True))
