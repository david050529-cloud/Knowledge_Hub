"""PDF text extraction, metadata heuristics, section detection and reference splitting."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from .errors import PDFExtractionError
from .models import ParsedPaper, Section

try:  # PyMuPDF >= 1.24 prefers the pymupdf import name.
    import pymupdf as fitz
except ImportError:  # pragma: no cover - compatibility with older installs
    import fitz  # type: ignore[no-redef]

DOI_PATTERN = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", re.IGNORECASE)
YEAR_PATTERN = re.compile(r"\b(19|20)\d{2}\b")

_LIGATURES = str.maketrans(
    {
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬀ": "ff",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "st",
        "ﬆ": "st",
        "\u00ad": "",
        "\u200b": "",
        "\ufeff": "",
    }
)

# Canonical section name -> possible heading texts.  Headings are compared after
# removing numbering and punctuation, lower-casing and collapsing whitespace.
SECTION_ALIASES: dict[str, set[str]] = {
    "abstract": {"abstract", "summary", "摘要", "内容摘要"},
    "introduction": {"introduction", "intro", "引言", "绪论", "研究背景", "背景"},
    "related_work": {
        "related work",
        "related works",
        "literature review",
        "review of related work",
        "相关工作",
        "文献综述",
    },
    "method": {
        "method",
        "methods",
        "methodology",
        "materials and methods",
        "materials & methods",
        "approach",
        "proposed method",
        "proposed approach",
        "proposed framework",
        "our method",
        "our approach",
        "方法",
        "研究方法",
        "模型与方法",
    },
    "experiments": {
        "experiment",
        "experiments",
        "experimental setup",
        "experimental settings",
        "experimental results",
        "实验",
        "实验设置",
    },
    "results": {"result", "results", "results and discussion", "结果", "实验结果", "结果与分析"},
    "discussion": {"discussion", "discussion and limitations", "讨论"},
    "conclusion": {"conclusion", "conclusions", "concluding remarks", "结论", "总结", "结语"},
    "limitations": {"limitation", "limitations", "局限性", "研究局限", "不足"},
    "future_work": {"future work", "future directions", "未来工作", "展望"},
    "references": {"references", "reference", "bibliography", "参考文献"},
    "acknowledgments": {
        "acknowledgment",
        "acknowledgments",
        "acknowledgement",
        "acknowledgements",
        "致谢",
    },
    "appendix": {"appendix", "appendices", "supplementary material", "附录"},
    "keywords": {"keywords", "key words", "index terms", "关键词"},
}

_ALIAS_TO_CANONICAL = {
    alias: canonical
    for canonical, aliases in SECTION_ALIASES.items()
    for alias in aliases
}

_GENERIC_TITLES = {"untitled", "document", "pdf", "paper", "manuscript", "microsoft word"}
_GENERIC_AUTHORS = {"unknown", "administrator", "admin", "author", "microsoft office user"}
_TITLE_NUMBER_PREFIX = re.compile(
    r"^(?:\d+(?:\.\d+)*[.)、]?|[IVXLC]+[.)]|[一二三四五六七八九十]+[、.])[\s.]*", re.IGNORECASE
)


def _clean_inline(value: str) -> str:
    value = value.translate(_LIGATURES)
    value = value.replace("\u00a0", " ")
    value = re.sub(r"[ \t]+", " ", value)
    return value.strip()


def _clean_page_text(text: str) -> str:
    text = text.translate(_LIGATURES)
    text = text.replace("\u00a0", " ").replace("\t", " ")
    # Rejoin words hyphenated across a PDF line break, but only for lower-case
    # continuation to avoid destroying intentional compounds.
    text = re.sub(r"(?<=\w)-\n(?=[a-z])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalize_heading(line: str) -> str | None:
    candidate = line.strip()
    if not candidate or len(candidate) > 120:
        return None
    candidate = re.sub(r"^[#*\s]+", "", candidate).strip("*# \t")
    candidate = _TITLE_NUMBER_PREFIX.sub("", candidate).strip(" \t:：.-—–")
    candidate = re.sub(r"\s+", " ", candidate).lower()
    return candidate or None


def _heading_key(line: str) -> str | None:
    normalized = _normalize_heading(line)
    if not normalized:
        return None
    if normalized in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[normalized]
    # Permit small trailing qualifiers such as "4 Experiments and Results".
    for alias in sorted(_ALIAS_TO_CANONICAL, key=len, reverse=True):
        if len(alias) >= 7 and normalized.startswith(alias + " "):
            return _ALIAS_TO_CANONICAL[alias]
    return None


def detect_sections(text: str) -> list[Section]:
    """Split extracted paper text using recognizable section headings.

    Section detection is intentionally heuristic: it works with text-only PDFs
    and never requires an external parser.  Unknown headings remain part of the
    preceding recognized section.
    """

    headings: list[tuple[int, int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        key = _heading_key(line)
        if key:
            headings.append((offset, offset + len(line), key))
        offset += len(line)

    if not headings:
        return [Section("body", text, 0, len(text))]

    sections: list[Section] = []
    for index, (heading_start, heading_end, name) in enumerate(headings):
        next_start = headings[index + 1][0] if index + 1 < len(headings) else len(text)
        raw = text[heading_end:next_start]
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw) - len(raw.rstrip())
        body = raw.strip()
        if not body:
            continue
        sections.append(
            Section(
                name=name,
                text=body,
                start=heading_end + leading,
                end=next_start - trailing,
            )
        )
    return sections or [Section("body", text, 0, len(text))]


def extract_abstract(full_text: str, sections: list[Section]) -> str:
    for section in sections:
        if section.name == "abstract" and section.text.strip():
            return re.sub(r"\s+", " ", section.text).strip()

    patterns = (
        r"(?is)\babstract\b\s*[:：—–-]?\s*(.{80,5000}?)(?=\n\s*(?:keywords?|key words|index terms|(?:1\.?|i\.?)\s*introduction|introduction)\b)",
        r"(?is)(?:摘要|内容摘要)\s*[:：—–-]?\s*(.{80,5000}?)(?=\n\s*(?:关键词|关键字|(?:1\.?|一[、.])\s*引言|引言)\b)",
    )
    for pattern in patterns:
        match = re.search(pattern, full_text)
        if match:
            return re.sub(r"\s+", " ", match.group(1)).strip()
    return ""


def extract_reference_section(full_text: str, sections: list[Section]) -> str:
    for section in sections:
        if section.name == "references":
            return section.text
    match = re.search(r"(?im)^\s*(?:references|bibliography|参考文献)\s*$", full_text)
    if match:
        return full_text[match.end() :]
    return ""


def _split_numbered(text: str) -> list[str]:
    pattern = re.compile(r"(?m)^\s*(?:\[\d+\]|\(\d+\)|\d+[.)])\s*")
    matches = list(pattern.finditer(text))
    if len(matches) < 2:
        return []
    entries: list[str] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        entry = text[match.end() : end].strip()
        if entry:
            entries.append(entry)
    return entries


def split_references(reference_text: str) -> list[str]:
    """Split a references block into individual entries.

    The parser prioritizes numbered references and blank-line separated entries.
    The line-based fallback is deliberately conservative and may leave a wrapped
    citation split into multiple raw entries; title matching in the resolver
    tolerates this.
    """

    if not reference_text.strip():
        return []
    entries = _split_numbered(reference_text)
    if entries:
        return entries

    blank_line_entries = [
        entry.strip() for entry in re.split(r"\n\s*\n", reference_text) if len(entry.strip()) >= 20
    ]
    if len(blank_line_entries) >= 2:
        return blank_line_entries

    line_entries = [line.strip() for line in reference_text.splitlines() if len(line.strip()) >= 20]
    return line_entries or [reference_text.strip()]


def clean_doi(value: str | None) -> str | None:
    if not value:
        return None
    match = DOI_PATTERN.search(value)
    if not match:
        return None
    doi = match.group(0).rstrip(".,;:)]}>\uff0c\u3002\uff1b")
    return doi if len(doi) >= 7 else None


def _authors_from_metadata(raw: str | None) -> list[str]:
    if not raw:
        return []
    value = _clean_inline(raw)
    if not value or value.lower() in _GENERIC_AUTHORS:
        return []
    if ";" in value:
        parts = value.split(";")
    elif " and " in value.lower():
        parts = re.split(r"\s+and\s+", value, flags=re.IGNORECASE)
    else:
        parts = value.split(",")
    result = [part.strip(" ,;") for part in parts if part.strip(" ,;")]
    return result


def _year_from_metadata(raw: str | None) -> int | None:
    if not raw:
        return None
    # PDF dates look like D:20240101000000Z, so the year is immediately followed
    # by month digits; a \b boundary after the year would not match.
    match = re.search(r"(?<!\d)(19|20)\d{2}", raw)
    if not match:
        return None
    year = int(match.group(0))
    return year if 1800 <= year <= 2200 else None


def _guess_title_from_page(page: Any) -> str:
    try:
        page_dict = page.get_text("dict")
    except Exception:  # noqa: BLE001  # pragma: no cover - defensive against malformed PDFs
        return ""
    candidates: list[tuple[float, str]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        spans = [span for line in block.get("lines", []) for span in line.get("spans", [])]
        text = " ".join(str(span.get("text", "")) for span in spans).strip()
        if not text or len(text) < 12 or len(text) > 400:
            continue
        lowered = text.lower()
        if "arxiv" in lowered or "doi" in lowered or "@" in text:
            continue
        sizes = [float(span.get("size", 0)) for span in spans if span.get("text")]
        if not sizes:
            continue
        candidates.append((max(sizes), _clean_inline(text)))
    if not candidates:
        return ""
    # The largest-font block is usually the title.  Break ties with length.
    candidates.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
    title = candidates[0][1]
    if len(title) > 300:
        title = title[:300].rsplit(" ", 1)[0]
    return title


def _guess_year_from_text(text: str) -> int | None:
    if not text:
        return None
    years = [int(match.group(0)) for match in YEAR_PATTERN.finditer(text)]
    years = [year for year in years if 1800 <= year <= 2200]
    if not years:
        return None
    # Prefer the most frequent year; this avoids picking the odd inline citation
    # when a publication year appears repeatedly on the front page.
    counts = Counter(years)
    return max(counts, key=lambda year: (counts[year], year))


def extract_pdf(path: str | Path, *, fallback_title: str | None = None) -> ParsedPaper:
    source = Path(path)
    if not source.exists():
        raise PDFExtractionError(f"PDF 文件不存在：{source}")
    try:
        document = fitz.open(source)
    except Exception as exc:
        raise PDFExtractionError(f"无法打开 PDF：{source}\n{exc}") from exc

    try:
        if document.needs_pass:
            raise PDFExtractionError("PDF 已加密，需要先移除密码保护后再导入。")
        metadata = dict(document.metadata or {})
        raw_pages = [document.load_page(index).get_text("text", sort=True) for index in range(document.page_count)]
        pages = [_clean_page_text(text) for text in raw_pages]
        if not any(len(page) >= 20 for page in pages):
            raise PDFExtractionError(
                "没有提取到可用文本，可能是扫描版 PDF。请先进行 OCR，本系统不内置 OCR。"
            )

        parts: list[str] = []
        page_starts: list[int] = []
        cursor = 0
        for page in pages:
            page_starts.append(cursor)
            parts.append(page)
            cursor += len(page) + 2
        full_text = "\n\n".join(parts)

        sections = detect_sections(full_text)
        reference_start = next(
            (section.start for section in sections if section.name == "references"),
            len(full_text),
        )
        front_limit = min(reference_start, page_starts[4] if len(page_starts) > 4 else len(full_text))
        front_text = full_text[:front_limit]
        year_scope = front_text[
            : page_starts[2] if len(page_starts) > 2 else len(front_text)
        ]

        title = _clean_inline(str(metadata.get("title") or ""))
        if len(title) < 4 or title.lower() in _GENERIC_TITLES:
            title = ""
            if pages:
                title = _guess_title_from_page(document.load_page(0))
        if not title:
            title = fallback_title or source.stem

        authors = _authors_from_metadata(metadata.get("author"))
        year = _year_from_metadata(metadata.get("creationDate")) or _year_from_metadata(
            metadata.get("modDate")
        )
        if year is None:
            year = _guess_year_from_text(year_scope)
        venue_raw = _clean_inline(str(metadata.get("subject") or ""))
        venue = venue_raw if venue_raw and len(venue_raw) <= 200 else None

        # Only the front matter is searched for the paper's own DOI.  Otherwise
        # a DOI printed inside a reference entry would be misattributed to the
        # citing paper.
        doi = clean_doi(front_text)

        abstract = extract_abstract(full_text, sections)
        reference_text = extract_reference_section(full_text, sections)
        references = split_references(reference_text)

        return ParsedPaper(
            title=title,
            authors=authors,
            year=year,
            venue=venue,
            doi=doi,
            abstract=abstract,
            full_text=full_text,
            pages=pages,
            page_starts=page_starts,
            sections=sections,
            references=references,
            page_count=document.page_count,
            metadata=metadata,
        )
    finally:
        document.close()
