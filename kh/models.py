"""Small, dependency-free data models shared across modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Section:
    name: str
    text: str
    start: int
    end: int


@dataclass
class ParsedPaper:
    title: str
    authors: list[str]
    year: int | None
    venue: str | None
    doi: str | None
    abstract: str
    full_text: str
    pages: list[str]
    page_starts: list[int]
    sections: list[Section]
    references: list[str]
    page_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_index: int
    section: str
    text: str
    page_start: int
    page_end: int


@dataclass
class AnalysisResult:
    title: str
    authors: list[str]
    year: int | None
    venue: str | None
    doi: str | None
    abstract: str
    domain: str
    tags: list[str]
    summary_markdown: str
    extraction: dict[str, Any]
    status: str
    error: str | None = None
    language: str = "zh"


@dataclass
class IngestResult:
    doc_id: int | None
    title: str
    original_filename: str
    status: str
    analysis_status: str
    embedding_status: str
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class SearchResult:
    doc_id: int
    title: str
    authors: list[str]
    year: int | None
    venue: str | None
    domain: str | None
    tags: list[str]
    score: float
    snippet: str
    sources: dict[str, Any] = field(default_factory=dict)
    chunk: str | None = None
    section: str | None = None


@dataclass
class SearchOutcome:
    query: str
    mode: str
    results: list[SearchResult]
    warnings: list[str] = field(default_factory=list)


@dataclass
class IngestOutcome:
    results: list[IngestResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
