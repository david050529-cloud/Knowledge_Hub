"""Full-text, semantic and reciprocal-rank-fusion retrieval."""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import replace

import numpy as np

from .config import Settings
from .db import Database
from .embeddings import EmbeddingClient
from .errors import KnowledgeHubError, RetrievalError
from .models import SearchOutcome, SearchResult
from .vector_store import VectorIndex

logger = logging.getLogger(__name__)

_FTS_WEIGHTS = (10.0, 4.0, 5.0, 1.0, 2.0)
_QUERY_PART_RE = re.compile(r'"([^"]+)"|([^\s"]+)')
_TRIM_CHARS = " \t\r\n.,;:!?，。；：！？、\"'()[]{}<>"


def _query_terms(query: str) -> list[str]:
    terms: list[str] = []
    for match in _QUERY_PART_RE.finditer(query or ""):
        term = (match.group(1) or match.group(2) or "").strip().strip(_TRIM_CHARS)
        if term and any(char.isalnum() for char in term) and term not in terms:
            terms.append(term)
    return terms


def _fts_quote(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def _snippet_around(text: str, terms: list[str], width: int = 320) -> str:
    compact = re.sub(r"\s+", " ", text or "").strip()
    if not compact:
        return ""
    lowered = compact.lower()
    positions = [lowered.find(term.lower()) for term in terms if term]
    positions = [position for position in positions if position >= 0]
    if not positions:
        return compact[:width] + ("…" if len(compact) > width else "")
    position = min(positions)
    start = max(0, position - width // 3)
    end = min(len(compact), start + width)
    return ("…" if start > 0 else "") + compact[start:end] + ("…" if end < len(compact) else "")


class Retriever:
    def __init__(
        self,
        settings: Settings,
        db: Database | None = None,
        embedding_client: EmbeddingClient | None = None,
        vector_index: VectorIndex | None = None,
    ):
        self.settings = settings
        self.db = db or Database(settings.database_path)
        self._embedding_client = embedding_client
        self.vector_index = vector_index or VectorIndex(self.db, settings)

    @property
    def embedding_client(self) -> EmbeddingClient:
        if self._embedding_client is None:
            self._embedding_client = EmbeddingClient(self.settings)
        return self._embedding_client

    # ----------------------------------------------------------------- keyword
    def keyword_search(
        self,
        query: str,
        *,
        limit: int | None = None,
        domain: str | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> list[SearchResult]:
        terms = _query_terms(query)
        if not terms:
            raise RetrievalError("检索词为空，请至少输入一个字母、数字或汉字词项。")
        if year_from is not None and year_to is not None and year_from > year_to:
            raise RetrievalError("起始年份不能晚于结束年份。")
        limit = int(limit or self.settings.retrieval.result_limit)
        limit = max(1, limit)

        long_terms = [term for term in terms if len(term) >= 3]
        short_terms = [term for term in terms if len(term) < 3]

        if long_terms:
            results, errored = self._fts_search(
                long_terms,
                short_terms,
                limit=limit,
                domain=domain,
                year_from=year_from,
                year_to=year_to,
                any_term=False,
            )
            if results:
                return results
            if errored and short_terms:
                # The full scan below handles arbitrary punctuation safely.
                return self._scan_search(
                    terms,
                    require_all=True,
                    limit=limit,
                    domain=domain,
                    year_from=year_from,
                    year_to=year_to,
                )
            if len(long_terms) > 1:
                results, errored = self._fts_search(
                    long_terms,
                    short_terms,
                    limit=limit,
                    domain=domain,
                    year_from=year_from,
                    year_to=year_to,
                    any_term=True,
                )
                if results:
                    return results
            if errored:
                return self._scan_search(
                    terms,
                    require_all=True,
                    limit=limit,
                    domain=domain,
                    year_from=year_from,
                    year_to=year_to,
                )
            return []

        results = self._scan_search(
            short_terms,
            require_all=True,
            limit=limit,
            domain=domain,
            year_from=year_from,
            year_to=year_to,
        )
        if results or len(short_terms) <= 1:
            return results
        return self._scan_search(
            short_terms,
            require_all=False,
            limit=limit,
            domain=domain,
            year_from=year_from,
            year_to=year_to,
        )

    def _fts_search(
        self,
        long_terms: list[str],
        short_terms: list[str],
        *,
        limit: int,
        domain: str | None,
        year_from: int | None,
        year_to: int | None,
        any_term: bool,
    ) -> tuple[list[SearchResult], bool]:
        operator = " OR " if any_term else " AND "
        match_query = operator.join(_fts_quote(term) for term in long_terms)
        score_weights = ", ".join(str(weight) for weight in _FTS_WEIGHTS)
        sql = (
            "SELECT documents_fts.rowid AS id, "
            f"bm25(documents_fts, {score_weights}) AS rank, "
            "snippet(documents_fts, 2, '', '', '…', 220) AS snippet "
            "FROM documents_fts JOIN documents d ON d.id = documents_fts.rowid "
            "WHERE documents_fts MATCH ?"
        )
        params: list[object] = [match_query]
        for term in short_terms:
            sql += (
                " AND instr(lower(documents_fts.title || ' ' || documents_fts.authors || ' ' || "
                "documents_fts.abstract || ' ' || documents_fts.body || ' ' || documents_fts.tags), "
                "lower(?)) > 0"
            )
            params.append(term)
        if domain:
            sql += " AND d.domain = ?"
            params.append(domain)
        if year_from is not None:
            sql += " AND d.year >= ?"
            params.append(year_from)
        if year_to is not None:
            sql += " AND d.year <= ?"
            params.append(year_to)
        sql += " ORDER BY rank LIMIT ?"
        params.append(int(limit))
        try:
            with self.db.connection() as conn:
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            logger.debug("FTS 查询失败，将回退到扫描：%s", exc)
            return [], True

        results: list[SearchResult] = []
        documents = self.db.get_documents_by_ids([int(row["id"]) for row in rows])
        for row in rows:
            document = documents.get(int(row["id"]))
            if not document:
                continue
            score = -float(row["rank"])
            snippet = str(row["snippet"] or "").strip()
            terms = long_terms + short_terms
            if not snippet or not any(term.casefold() in snippet.casefold() for term in terms):
                snippet = _snippet_around(
                    str(document.get("abstract") or document["title"]),
                    terms,
                )
            results.append(
                SearchResult(
                    doc_id=int(document["id"]),
                    title=document["title"],
                    authors=document.get("authors", []),
                    year=document.get("year"),
                    venue=document.get("venue"),
                    domain=document.get("domain"),
                    tags=document.get("tags", []),
                    score=score,
                    snippet=snippet,
                    sources={"keyword": score},
                )
            )
        return results, False

    def _scan_search(
        self,
        terms: list[str],
        *,
        require_all: bool,
        limit: int,
        domain: str | None,
        year_from: int | None,
        year_to: int | None,
    ) -> list[SearchResult]:
        if not terms:
            return []
        sql = (
            "SELECT documents_fts.rowid AS id, documents_fts.title, documents_fts.authors, "
            "documents_fts.abstract, documents_fts.body, documents_fts.tags "
            "FROM documents_fts JOIN documents d ON d.id = documents_fts.rowid WHERE 1=1"
        )
        params: list[object] = []
        conditions: list[str] = []
        for term in terms:
            conditions.append(
                "instr(lower(documents_fts.title || ' ' || documents_fts.authors || ' ' || "
                "documents_fts.abstract || ' ' || documents_fts.body || ' ' || documents_fts.tags), "
                "lower(?)) > 0"
            )
            params.append(term)
        sql += " AND " + ("(" + " OR ".join(conditions) + ")" if not require_all else " AND ".join(conditions))
        if domain:
            sql += " AND d.domain = ?"
            params.append(domain)
        if year_from is not None:
            sql += " AND d.year >= ?"
            params.append(year_from)
        if year_to is not None:
            sql += " AND d.year <= ?"
            params.append(year_to)

        with self.db.connection() as conn:
            rows = conn.execute(sql, params).fetchall()

        scored: list[tuple[float, SearchResult]] = []
        for row in rows:
            title = str(row["title"] or "")
            authors = str(row["authors"] or "")
            abstract = str(row["abstract"] or "")
            body = str(row["body"] or "")
            tags = str(row["tags"] or "")
            searchable = {
                "title": title.lower(),
                "authors": authors.lower(),
                "abstract": abstract.lower(),
                "body": body.lower(),
                "tags": tags.lower(),
            }
            score = 0.0
            for term in terms:
                needle = term.lower()
                score += 8.0 * searchable["title"].count(needle)
                score += 2.0 * searchable["authors"].count(needle)
                score += 4.0 * searchable["abstract"].count(needle)
                score += 1.0 * searchable["body"].count(needle)
                score += 3.0 * searchable["tags"].count(needle)
            snippet_source = body or abstract
            snippet = _snippet_around(snippet_source, terms)
            scored.append(
                (
                    score,
                    SearchResult(
                        doc_id=int(row["id"]),
                        title=title,
                        authors=[],
                        year=None,
                        venue=None,
                        domain=None,
                        tags=[],
                        score=score,
                        snippet=snippet,
                        sources={"keyword": score},
                    ),
                )
            )

        scored.sort(key=lambda item: (-item[0], item[1].doc_id))
        top = scored[: int(limit)]
        documents = self.db.get_documents_by_ids([result.doc_id for _, result in top])
        results: list[SearchResult] = []
        for score, result in top:
            document = documents.get(result.doc_id)
            if not document:
                continue
            results.append(
                replace(
                    result,
                    title=document["title"],
                    authors=document.get("authors", []),
                    year=document.get("year"),
                    venue=document.get("venue"),
                    domain=document.get("domain"),
                    tags=document.get("tags", []),
                    score=score,
                )
            )
        return results

    # ---------------------------------------------------------------- semantic
    def semantic_search(
        self,
        query: str,
        *,
        limit: int | None = None,
        domain: str | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> list[SearchResult]:
        if not query or not query.strip():
            raise RetrievalError("检索词为空。")
        if year_from is not None and year_to is not None and year_from > year_to:
            raise RetrievalError("起始年份不能晚于结束年份。")

        client = self.embedding_client
        model = client.model_name
        if self.db.embedding_signature(model)[0] == 0:
            raise RetrievalError(
                f"当前 embedding 模型 {model} 还没有可用向量。请先完成入库向量化，"
                "或运行 `kh reindex --embeddings`。"
            )
        vector = client.embed([query])[0]
        configured = int(limit or self.settings.retrieval.result_limit)
        pool = max(configured * 4, self.settings.retrieval.semantic_limit)
        hits = self.vector_index.search(
            np.asarray(vector, dtype=np.float32),
            model,
            pool,
            domain=domain,
            year_from=year_from,
            year_to=year_to,
        )

        grouped: dict[int, tuple[float, int]] = {}
        for hit in hits:
            if hit.doc_id not in grouped or hit.score > grouped[hit.doc_id][0]:
                grouped[hit.doc_id] = (hit.score, hit.chunk_id)
        if not grouped:
            return []

        documents = self.db.get_documents_by_ids(grouped)
        chunks = self.db.chunks_by_ids([chunk_id for _, chunk_id in grouped.values()])
        results: list[SearchResult] = []
        for doc_id, (score, chunk_id) in sorted(grouped.items(), key=lambda item: -item[1][0]):
            document = documents.get(doc_id)
            chunk = chunks.get(chunk_id)
            if not document or not chunk:
                continue
            snippet = _snippet_around(chunk["text"], _query_terms(query)) or str(chunk["text"])[:320]
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    title=document["title"],
                    authors=document.get("authors", []),
                    year=document.get("year"),
                    venue=document.get("venue"),
                    domain=document.get("domain"),
                    tags=document.get("tags", []),
                    score=float(score),
                    snippet=snippet,
                    sources={
                        "semantic": float(score),
                        "chunk_id": chunk_id,
                        "section": chunk.get("section"),
                        "page_start": chunk.get("page_start"),
                        "page_end": chunk.get("page_end"),
                    },
                    chunk=str(chunk["text"]),
                    section=chunk.get("section"),
                )
            )
        return results[: configured]

    # ------------------------------------------------------------------ hybrid
    def hybrid_search(
        self,
        query: str,
        *,
        limit: int | None = None,
        domain: str | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> SearchOutcome:
        wanted = int(limit or self.settings.retrieval.result_limit)
        keyword_limit = max(wanted, self.settings.retrieval.keyword_limit)
        semantic_limit = max(wanted, self.settings.retrieval.semantic_limit)
        keyword_results = self.keyword_search(
            query,
            limit=keyword_limit,
            domain=domain,
            year_from=year_from,
            year_to=year_to,
        )
        semantic_results: list[SearchResult] = []
        warnings: list[str] = []
        try:
            semantic_results = self.semantic_search(
                query,
                limit=semantic_limit,
                domain=domain,
                year_from=year_from,
                year_to=year_to,
            )
        except KnowledgeHubError as exc:
            warnings.append(f"语义检索未执行：{exc}")
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.exception("语义检索异常")
            warnings.append(f"语义检索失败，已仅返回全文检索结果：{exc}")
        if not semantic_results and not any("语义检索" in warning for warning in warnings):
            warnings.append(
                "语义检索没有命中。可能是筛选条件、尚未生成向量，或 embedding 配置与索引不一致。"
            )

        combined: dict[int, dict[str, object]] = {}
        k = self.settings.retrieval.rrf_k
        for source, weight, ordered in (
            ("keyword", self.settings.retrieval.keyword_weight, keyword_results),
            ("semantic", self.settings.retrieval.semantic_weight, semantic_results),
        ):
            for rank, result in enumerate(ordered, start=1):
                if weight <= 0:
                    continue
                contribution = weight / (k + rank)
                entry = combined.get(result.doc_id)
                if entry is None:
                    merged = replace(
                        result,
                        score=contribution,
                        sources=dict(result.sources),
                    )
                    entry = {"result": merged, "score": contribution}
                    combined[result.doc_id] = entry
                else:
                    entry["score"] = float(entry["score"]) + contribution
                    merged = entry["result"]
                    assert isinstance(merged, SearchResult)
                    merged.sources.update(result.sources)
                    if not merged.snippet and result.snippet:
                        merged.snippet = result.snippet
                    if not merged.chunk and result.chunk:
                        merged.chunk = result.chunk
                        merged.section = result.section
        results: list[SearchResult] = []
        for entry in combined.values():
            result = entry["result"]
            assert isinstance(result, SearchResult)
            result.score = float(entry["score"])
            result.sources["rrf"] = result.score
            results.append(result)
        results.sort(key=lambda item: (-item.score, item.doc_id))
        return SearchOutcome(query=query, mode="hybrid", results=results[:wanted], warnings=warnings)

    # ------------------------------------------------------------------- entry
    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        limit: int | None = None,
        domain: str | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> SearchOutcome:
        normalized = (mode or "hybrid").strip().lower()
        if normalized == "hybrid":
            return self.hybrid_search(
                query,
                limit=limit,
                domain=domain,
                year_from=year_from,
                year_to=year_to,
            )
        if normalized == "keyword":
            results = self.keyword_search(
                query,
                limit=limit,
                domain=domain,
                year_from=year_from,
                year_to=year_to,
            )
            return SearchOutcome(query=query, mode="keyword", results=results)
        if normalized == "semantic":
            results = self.semantic_search(
                query,
                limit=limit,
                domain=domain,
                year_from=year_from,
                year_to=year_to,
            )
            return SearchOutcome(query=query, mode="semantic", results=results)
        raise RetrievalError("检索模式只支持 hybrid、keyword 或 semantic。")
