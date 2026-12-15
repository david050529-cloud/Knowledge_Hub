"""High-level library orchestration: ingest, analyze, embed, resolve and search."""

from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path
from typing import Any

from .analysis import analyze_paper
from .chunking import chunk_paper
from .config import Settings, load_taxonomy
from .db import Database
from .embeddings import EmbeddingClient
from .errors import (
    KnowledgeHubError,
    NotFoundError,
    PDFExtractionError,
)
from .graph import build_citation_graph, graph_stats
from .llm import LLMClient
from .models import AnalysisResult, Chunk, IngestResult, ParsedPaper, SearchOutcome
from .pdf_parser import (
    clean_doi,
    detect_sections,
    extract_pdf,
    extract_reference_section,
    split_references,
)
from .references import resolve_references
from .retrieval import Retriever

logger = logging.getLogger(__name__)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def discover_pdfs(paths: list[str | Path], *, recursive: bool = False) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if path.is_dir():
            pattern = "**/*.pdf" if recursive else "*.pdf"
            candidates = path.glob(pattern)
        elif path.is_file() and path.suffix.lower() == ".pdf":
            candidates = [path]
        else:
            raise PDFExtractionError(f"不是 PDF 文件或目录：{path}")
        for candidate in candidates:
            if candidate.is_file() and candidate.suffix.lower() == ".pdf":
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
    return sorted(found)


class Library:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.settings.ensure_directories()
        self.db = Database(settings.database_path)
        self.db.init_schema()
        self.taxonomy = load_taxonomy(settings)
        self._llm: LLMClient | None = None
        self._llm_built = False
        self._embedding_client: EmbeddingClient | None = None
        self._retriever: Retriever | None = None

    # ----------------------------------------------------------------- clients
    @property
    def llm(self) -> LLMClient | None:
        if self.settings.llm.provider == "mock":
            return None
        if not self._llm_built:
            self._llm = LLMClient(self.settings)
            self._llm_built = True
        return self._llm

    @property
    def embeddings(self) -> EmbeddingClient:
        if self._embedding_client is None:
            self._embedding_client = EmbeddingClient(self.settings)
        return self._embedding_client

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(
                self.settings,
                self.db,
                embedding_client=self._embedding_client,
            )
        return self._retriever

    # ----------------------------------------------------------------- ingest
    def add_pdf(
        self,
        path: str | Path,
        *,
        original_filename: str | None = None,
        use_llm: bool = True,
        use_embeddings: bool = True,
    ) -> IngestResult:
        source = Path(path).expanduser().resolve()
        if not source.exists() or not source.is_file():
            raise PDFExtractionError(f"文件不存在：{source}")
        if source.suffix.lower() != ".pdf":
            raise PDFExtractionError(f"仅支持 PDF 文件：{source}")
        original = Path(original_filename or source.name).name
        sha = file_sha256(source)
        existing = self.db.get_document_by_sha(sha)
        if existing:
            self.resolve_references()
            return IngestResult(
                doc_id=int(existing["id"]),
                title=existing["title"],
                original_filename=original,
                status="skipped",
                analysis_status=existing["analysis_status"],
                embedding_status=existing["embedding_status"],
                warnings=["该 PDF 已存在（按 SHA-256 去重），本次跳过。"],
            )

        destination = self.settings.pdf_dir / f"{sha}.pdf"
        if not destination.exists():
            shutil.copyfile(source, destination)
        fallback_title = Path(original).stem
        paper = extract_pdf(destination, fallback_title=fallback_title)

        warnings: list[str] = []
        analysis = self._analyze(paper, use_llm=use_llm, warnings=warnings)
        if analysis.error:
            warnings.append(f"大模型分析未完成，已降级为本地摘要：{analysis.error}")
        chunks = chunk_paper(paper, self.settings.chunking)
        summary_relative = f"summaries/{sha}.md"
        summary_path = self.settings.data_dir / summary_relative
        summary_path.write_text(analysis.summary_markdown, encoding="utf-8")
        reference_rows = self._reference_rows(paper)

        initial_embedding_status = "pending" if use_embeddings and chunks else "skipped"
        record = {
            "sha256": sha,
            "title": analysis.title,
            "authors": analysis.authors,
            "year": analysis.year,
            "venue": analysis.venue,
            "doi": analysis.doi,
            "abstract": analysis.abstract,
            "domain": analysis.domain,
            "tags": analysis.tags,
            "summary_markdown": analysis.summary_markdown,
            "extraction": analysis.extraction,
            "source_path": f"pdfs/{sha}.pdf",
            "summary_path": summary_relative,
            "original_filename": original,
            "full_text": paper.full_text,
            "page_count": paper.page_count,
            "analysis_status": analysis.status,
            "analysis_error": analysis.error,
            "embedding_status": initial_embedding_status,
            "embedding_error": None,
            "llm_provider": (
                self.settings.llm.provider if analysis.status in {"llm", "heuristic_fallback"} else None
            ),
            "llm_model": (
                self.settings.llm.model if analysis.status in {"llm", "heuristic_fallback"} else None
            ),
            "embedding_model": None,
            "language": self.settings.language,
        }

        with self.db.transaction() as conn:
            doc_id = self.db.insert_document(record, conn=conn)
            chunk_ids = self.db.replace_chunks(doc_id, chunks, conn=conn)
            self.db.replace_references(doc_id, reference_rows, conn=conn)
            self.db.refresh_fts(
                doc_id,
                index_full_text=self.settings.chunking.index_full_text,
                conn=conn,
            )

        embedding_status = initial_embedding_status
        if use_embeddings and chunks:
            try:
                self._embed_document(doc_id, analysis.title, chunks, chunk_ids)
                embedding_status = "ok"
            except (KnowledgeHubError, ValueError) as exc:  # ingestion remains useful without vectors
                logger.warning("向量化失败（doc %s）：%s", doc_id, exc)
                embedding_status = "failed"
                warnings.append(f"向量化失败，全文检索仍可用：{exc}")
                self.db.finish_embedding(doc_id, "failed", str(exc), self._embedding_model_name())

        self.resolve_references()
        return IngestResult(
            doc_id=doc_id,
            title=analysis.title,
            original_filename=original,
            status="created",
            analysis_status=analysis.status,
            embedding_status=embedding_status,
            warnings=warnings,
        )

    def add_pdf_bytes(
        self,
        content: bytes,
        filename: str,
        *,
        use_llm: bool = True,
        use_embeddings: bool = True,
    ) -> IngestResult:
        safe_name = Path(filename or "upload.pdf").name
        if not safe_name.lower().endswith(".pdf"):
            safe_name += ".pdf"
        digest = hashlib.sha256(content).hexdigest()
        inbox = self.settings.inbox_dir / f"{digest}.pdf"
        inbox.write_bytes(content)
        try:
            return self.add_pdf(
                inbox,
                original_filename=safe_name,
                use_llm=use_llm,
                use_embeddings=use_embeddings,
            )
        finally:
            inbox.unlink(missing_ok=True)

    def _analysis_without_llm(
        self,
        paper: ParsedPaper,
        *,
        error: str | None = None,
    ) -> AnalysisResult:
        result = analyze_paper(
            paper,
            self.settings,
            self.taxonomy,
            None,
            use_llm=False,
        )
        if error:
            result.status = "heuristic_fallback"
            result.error = error
        return result

    def _analyze(
        self,
        paper: ParsedPaper,
        *,
        use_llm: bool,
        warnings: list[str],
    ) -> AnalysisResult:
        if not use_llm or self.settings.llm.provider == "mock":
            return self._analysis_without_llm(paper)
        try:
            client = self.llm
        except KnowledgeHubError as exc:
            if self.settings.llm.on_error == "fail":
                raise
            warnings.append(f"大模型客户端未启用：{exc}")
            return self._analysis_without_llm(paper, error=str(exc))
        return analyze_paper(paper, self.settings, self.taxonomy, client, use_llm=True)

    def _reference_rows(self, paper: ParsedPaper) -> list[dict[str, Any]]:
        return [{"raw": entry, "doi": clean_doi(entry)} for entry in paper.references if entry.strip()]

    def _embedding_model_name(self) -> str | None:
        try:
            return self.embeddings.model_name
        except KnowledgeHubError:
            return None

    def _embed_document(
        self,
        doc_id: int,
        title: str,
        chunks: list[Chunk],
        chunk_ids: list[int],
    ) -> None:
        if not chunks:
            self.db.finish_embedding(doc_id, "skipped", "没有可向量化的文本块。", None)
            return
        texts = [f"{title}\n{chunk.section}\n{chunk.text}" for chunk in chunks]
        vectors = self.embeddings.embed(texts)
        if len(vectors) != len(chunk_ids):
            raise ValueError(f"向量数量不匹配：{len(vectors)} != {len(chunk_ids)}")
        rows = [
            (chunk_id, int(vector.size), vector.astype("float32").tobytes())
            for chunk_id, vector in zip(chunk_ids, vectors)
        ]
        self.db.store_embeddings(doc_id, rows, self.embeddings.model_name)
        self.db.finish_embedding(doc_id, "ok", None, self.embeddings.model_name)

    # --------------------------------------------------------------- reanalyze
    def _paper_from_document(self, document: dict[str, Any]) -> ParsedPaper:
        pdf_path = self.settings.data_dir / str(document.get("source_path") or "")
        if pdf_path.exists():
            paper = extract_pdf(pdf_path, fallback_title=document.get("original_filename") or None)
        else:
            full_text = str(document.get("full_text") or "")
            sections = detect_sections(full_text)
            reference_text = extract_reference_section(full_text, sections)
            paper = ParsedPaper(
                title=str(document.get("title") or "Untitled"),
                authors=list(document.get("authors") or []),
                year=document.get("year"),
                venue=document.get("venue"),
                doi=document.get("doi"),
                abstract=str(document.get("abstract") or ""),
                full_text=full_text,
                pages=[full_text],
                page_starts=[0],
                sections=sections,
                references=split_references(reference_text),
                page_count=int(document.get("page_count") or 0),
            )
        paper.title = str(document.get("title") or paper.title)
        paper.authors = list(document.get("authors") or paper.authors)
        paper.year = document.get("year") or paper.year
        paper.venue = document.get("venue") if document.get("venue") is not None else paper.venue
        paper.doi = document.get("doi") or paper.doi
        paper.abstract = str(document.get("abstract") or paper.abstract)
        return paper

    def reanalyze(
        self,
        doc_id: int,
        *,
        use_llm: bool = True,
        use_embeddings: bool = False,
    ) -> IngestResult:
        document = self.db.get_document(doc_id)
        if not document:
            raise NotFoundError(f"文献不存在：{doc_id}")
        warnings: list[str] = []
        paper = self._paper_from_document(document)
        analysis = self._analyze(paper, use_llm=use_llm, warnings=warnings)
        if analysis.error:
            warnings.append(f"大模型分析未完成，已降级为本地摘要：{analysis.error}")
        summary_path = self.settings.data_dir / (document.get("summary_path") or f"summaries/{document['sha256']}.md")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(analysis.summary_markdown, encoding="utf-8")

        old_title = document.get("title")
        fields: dict[str, Any] = {
            "title": analysis.title,
            "authors": analysis.authors,
            "year": analysis.year,
            "venue": analysis.venue,
            "doi": analysis.doi,
            "abstract": analysis.abstract,
            "domain": analysis.domain,
            "tags": analysis.tags,
            "summary_markdown": analysis.summary_markdown,
            "extraction": analysis.extraction,
            "summary_path": document.get("summary_path") or f"summaries/{document['sha256']}.md",
            "analysis_status": analysis.status,
            "analysis_error": analysis.error,
            "llm_provider": (
                self.settings.llm.provider if analysis.status in {"llm", "heuristic_fallback"} else None
            ),
            "llm_model": (
                self.settings.llm.model if analysis.status in {"llm", "heuristic_fallback"} else None
            ),
            "language": self.settings.language,
        }
        self.db.update_document(doc_id, fields)
        self.db.refresh_fts(
            doc_id,
            index_full_text=self.settings.chunking.index_full_text,
        )

        embedding_status = document.get("embedding_status") or "skipped"
        chunks = self.db.get_chunks(doc_id)
        if use_embeddings and chunks:
            try:
                chunk_objects = [
                    Chunk(
                        chunk_index=int(chunk["chunk_index"]),
                        section=str(chunk.get("section") or ""),
                        text=str(chunk["text"]),
                        page_start=int(chunk.get("page_start") or 1),
                        page_end=int(chunk.get("page_end") or 1),
                    )
                    for chunk in chunks
                ]
                self._embed_document(
                    doc_id,
                    analysis.title,
                    chunk_objects,
                    [int(chunk["id"]) for chunk in chunks],
                )
                embedding_status = "ok"
            except (KnowledgeHubError, ValueError) as exc:
                embedding_status = "failed"
                warnings.append(f"重新向量化失败：{exc}")
                self.db.finish_embedding(doc_id, "failed", str(exc), self._embedding_model_name())
        elif document.get("embedding_status") in {"ok", "stale"} and old_title != analysis.title:
            self.db.update_document(doc_id, {"embedding_status": "stale"})
            embedding_status = "stale"
            warnings.append("标题发生变化，旧向量未重建；建议运行 `kh reindex --embeddings`。")

        self.resolve_references()
        return IngestResult(
            doc_id=doc_id,
            title=analysis.title,
            original_filename=str(document.get("original_filename") or ""),
            status="updated",
            analysis_status=analysis.status,
            embedding_status=embedding_status,
            warnings=warnings,
        )

    def reembed_all(self) -> dict[str, Any]:
        documents = self.db.list_documents(limit=100000, include_full_text=False)
        if not documents:
            return {"documents": 0, "chunks": 0, "failed": 0, "warnings": []}
        client = self.embeddings
        model = client.model_name
        warnings: list[str] = []
        total_chunks = 0
        failed = 0
        processed = 0
        for document in documents:
            chunks = self.db.get_chunks(int(document["id"]))
            if not chunks:
                continue
            try:
                chunk_objects = [
                    Chunk(
                        chunk_index=int(chunk["chunk_index"]),
                        section=str(chunk.get("section") or ""),
                        text=str(chunk["text"]),
                        page_start=int(chunk.get("page_start") or 1),
                        page_end=int(chunk.get("page_end") or 1),
                    )
                    for chunk in chunks
                ]
                texts = [
                    f"{document['title']}\n{chunk.section}\n{chunk.text}"
                    for chunk in chunk_objects
                ]
                vectors = client.embed(texts)
                if len(vectors) != len(chunks):
                    raise ValueError("向量数量与文本块数量不一致。")
                rows = [
                    (int(chunk["id"]), int(vector.size), vector.astype("float32").tobytes())
                    for chunk, vector in zip(chunks, vectors)
                ]
                self.db.store_embeddings(int(document["id"]), rows, model)
                self.db.finish_embedding(int(document["id"]), "ok", None, model)
                total_chunks += len(chunks)
                processed += 1
            except (KnowledgeHubError, ValueError) as exc:
                failed += 1
                warnings.append(f"文献 {document['id']} 重新向量化失败：{exc}")
                self.db.finish_embedding(int(document["id"]), "failed", str(exc), model)
        self._embedding_client = client
        return {
            "documents": processed,
            "chunks": total_chunks,
            "failed": failed,
            "warnings": warnings,
            "model": model,
        }

    # ------------------------------------------------------------------ search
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
        return self.retriever.search(
            query,
            mode=mode,
            limit=limit,
            domain=domain,
            year_from=year_from,
            year_to=year_to,
        )

    # --------------------------------------------------------------- refs/graph
    def resolve_references(self) -> dict[str, int]:
        return resolve_references(self.db)

    def rebuild_fts(self) -> int:
        return self.db.rebuild_fts(index_full_text=self.settings.chunking.index_full_text)

    def graph(self, *, include_external: bool = False):
        return build_citation_graph(self.db, include_external=include_external)

    def graph_stats(self, *, include_external: bool = False) -> dict[str, Any]:
        return graph_stats(self.graph(include_external=include_external))

    def stats(self) -> dict[str, Any]:
        return self.db.stats()

    def list_documents(self, *, domain: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        return self.db.list_documents(domain=domain, limit=limit, include_full_text=False)

    def get_document(self, doc_id: int) -> dict[str, Any] | None:
        return self.db.get_document(doc_id)

    def get_domains(self) -> list[str]:
        return self.db.list_domains()
