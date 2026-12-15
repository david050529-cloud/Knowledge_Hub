from __future__ import annotations

from kh.chunking import chunk_paper
from kh.config import ChunkingSettings
from kh.models import ParsedPaper, Section


def _paper(sections: list[tuple[str, str]]) -> ParsedPaper:
    text = "\n\n".join(body for _, body in sections)
    return ParsedPaper(
        title="Test paper",
        authors=["A. Author"],
        year=2024,
        venue=None,
        doi=None,
        abstract=sections[0][1],
        full_text=text,
        pages=[text],
        page_starts=[0],
        sections=[
            Section(name=name, text=body, start=0, end=len(body))
            for name, body in sections
        ],
        references=[],
        page_count=1,
    )


def test_short_section_is_kept_as_its_own_chunk():
    paper = _paper(
        [
            ("abstract", "A" * 120),
            ("method", "B" * 250),
            ("limitations", "Small but important limitation."),
            ("references", "Reference text should never become a chunk."),
        ]
    )
    chunks = chunk_paper(
        paper,
        ChunkingSettings(target_chars=180, overlap_chars=30, min_chars=50, index_full_text=True),
    )
    sections = [chunk.section for chunk in chunks]
    assert "limitations" in sections
    assert "references" not in sections
    assert any(chunk.text == "Small but important limitation." for chunk in chunks)


def test_long_section_is_split_with_overlap():
    material = " ".join(f"Sentence number {index} describes a method detail." for index in range(40))
    paper = _paper([("method", material)])
    chunks = chunk_paper(
        paper,
        ChunkingSettings(target_chars=300, overlap_chars=60, min_chars=20, index_full_text=True),
    )
    assert len(chunks) > 2
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(len(chunk.text) <= 360 for chunk in chunks)
