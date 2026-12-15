"""Section-aware, character-budgeted chunking with page attribution."""

from __future__ import annotations

import bisect
import re

from .config import ChunkingSettings
from .models import Chunk, ParsedPaper, Section

# Sections whose contents are not useful for retrieval / analysis.
EXCLUDED_SECTIONS = {"references", "acknowledgments", "keywords"}

_SENTENCE_END = re.compile(r"[。！？!?；;]|[.!?](?=\s|$)")


def _page_for_offset(page_starts: list[int], offset: int) -> int:
    if not page_starts:
        return 1
    index = bisect.bisect_right(page_starts, max(0, offset)) - 1
    return max(1, index + 1)


def _find_cut(text: str, start: int, hard_end: int, target: int) -> int:
    """Pick a sentence boundary near hard_end, falling back to whitespace."""

    lower_bound = start + max(target // 2, 1)
    if lower_bound >= hard_end:
        return hard_end
    window = text[lower_bound:hard_end]
    last_boundary = None
    for match in _SENTENCE_END.finditer(window):
        last_boundary = lower_bound + match.end()
    if last_boundary and last_boundary > lower_bound:
        return last_boundary
    whitespace = window.rfind(" ")
    if whitespace > 0:
        return lower_bound + whitespace + 1
    newline = window.rfind("\n")
    if newline > 0:
        return lower_bound + newline + 1
    return hard_end


def _section_chunks(
    text: str,
    *,
    section_name: str,
    section_start: int,
    page_starts: list[int],
    target: int,
    overlap: int,
) -> list[tuple[str, str, int, int]]:
    results: list[tuple[str, str, int, int]] = []
    length = len(text)
    start = 0
    while start < length:
        hard_end = min(length, start + target)
        end = length if hard_end == length else _find_cut(text, start, hard_end, target)
        if end <= start:
            end = min(length, start + target)
        chunk_text = text[start:end].strip()
        if chunk_text:
            absolute_start = section_start + start
            absolute_end = section_start + end
            page_start = _page_for_offset(page_starts, absolute_start)
            page_end = _page_for_offset(page_starts, max(absolute_start, absolute_end - 1))
            results.append((section_name, chunk_text, page_start, page_end))
        if end >= length:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return results


def chunk_paper(paper: ParsedPaper, settings: ChunkingSettings) -> list[Chunk]:
    """Return chunks for a parsed paper, excluding references and boilerplate."""

    usable = [
        section
        for section in paper.sections
        if section.name not in EXCLUDED_SECTIONS and section.text.strip()
    ]
    if paper.abstract and "abstract" not in {section.name for section in usable}:
        squashed_abstract = re.sub(r"\s+", "", paper.abstract[:240])
        covered = any(
            squashed_abstract in re.sub(r"\s+", "", section.text)
            for section in usable
        )
        if squashed_abstract and not covered:
            usable.insert(
                0,
                Section(
                    name="abstract",
                    text=paper.abstract,
                    start=0,
                    end=len(paper.abstract),
                ),
            )

    chunks: list[Chunk] = []
    for section in usable:
        text = section.text
        if not text:
            continue
        for section_name, chunk_text, page_start, page_end in _section_chunks(
            text,
            section_name=section.name,
            section_start=section.start,
            page_starts=paper.page_starts,
            target=settings.target_chars,
            overlap=settings.overlap_chars,
        ):
            if len(chunk_text) < settings.min_chars and chunks and chunks[-1].section == section_name:
                # A tiny tail inside the same section is usually overlap noise.
                # Short first chunks of a new section are kept: a short
                # "Limitations" section can still be important.
                continue
            chunks.append(
                Chunk(
                    chunk_index=len(chunks),
                    section=section_name,
                    text=chunk_text,
                    page_start=page_start,
                    page_end=page_end,
                )
            )
    if not chunks and paper.full_text.strip():
        text = paper.full_text[: settings.target_chars]
        chunks.append(
            Chunk(
                chunk_index=0,
                section="body",
                text=text.strip(),
                page_start=1,
                page_end=_page_for_offset(paper.page_starts, max(0, len(text) - 1)),
            )
        )
    return chunks
