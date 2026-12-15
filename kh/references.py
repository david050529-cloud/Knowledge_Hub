"""Reference entry preparation and citation resolution.

Reference parsing is heuristic.  Resolution is intentionally conservative: it
only links a reference to an in-library paper when a DOI matches, or when the
paper's full normalized title appears in the reference text.  Unresolved entries
stay in the table for transparency and can be resolved later.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from .db import Database
from .models import Section
from .pdf_parser import clean_doi, extract_reference_section, split_references


def normalize_title(value: str) -> str:
    text = unicodedata.normalize("NFKD", value or "")
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.casefold()
    text = re.sub(r"[^0-9a-z\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _distinctive(key: str) -> bool:
    compact = key.replace(" ", "")
    cjk_chars = sum(
        1
        for char in compact
        if "\u3400" <= char <= "\u9fff" or "\u3040" <= char <= "\u30ff" or "\uac00" <= char <= "\ud7af"
    )
    if cjk_chars >= 10:
        return True
    return len(compact) >= 18


def prepare_reference_records(reference_text: str) -> list[dict[str, Any]]:
    return [{"raw": entry, "doi": clean_doi(entry)} for entry in split_references(reference_text)]


def extract_from_paper(full_text: str, sections: list[Section]) -> list[dict[str, Any]]:
    reference_text = extract_reference_section(full_text, sections)
    return prepare_reference_records(reference_text)


def resolve_references(db: Database) -> dict[str, int]:
    """Resolve unresolved reference rows against the current library."""

    docs = db.documents_for_resolution()
    doi_map: dict[str, int] = {}
    title_candidates: list[tuple[str, int]] = []
    for doc in docs:
        doi = clean_doi(doc.get("doi"))
        if doi:
            doi_map.setdefault(doi.casefold(), int(doc["id"]))
        key = normalize_title(doc.get("title") or "")
        if _distinctive(key):
            title_candidates.append((key, int(doc["id"])))
    title_candidates.sort(key=lambda item: len(item[0]), reverse=True)

    unresolved = db.unresolved_references()
    resolved = 0
    for reference in unresolved:
        source_id = int(reference["source_doc_id"])
        target_id: int | None = None
        resolved_by: str | None = None

        doi = clean_doi(reference.get("doi")) or clean_doi(reference.get("raw"))
        if doi:
            candidate = doi_map.get(doi.casefold())
            if candidate is not None and candidate != source_id:
                target_id = candidate
                resolved_by = "doi"

        if target_id is None:
            padded_ref = f" {normalize_title(reference.get('raw') or '')} "
            for key, candidate in title_candidates:
                if candidate == source_id:
                    continue
                if f" {key} " in padded_ref:
                    target_id = candidate
                    resolved_by = "title"
                    break

        if target_id is not None:
            db.set_reference_target(int(reference["id"]), target_id, resolved_by)
            resolved += 1

    return {"scanned": len(unresolved), "resolved": resolved}
