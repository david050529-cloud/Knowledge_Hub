"""SQLite persistence: documents, chunks, embeddings, references and FTS5."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import Chunk

SCHEMA_VERSION = "1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sha256 TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    authors TEXT NOT NULL DEFAULT '[]',
    year INTEGER,
    venue TEXT,
    doi TEXT,
    abstract TEXT,
    domain TEXT,
    tags TEXT NOT NULL DEFAULT '[]',
    summary_markdown TEXT NOT NULL DEFAULT '',
    extraction_json TEXT NOT NULL DEFAULT '{}',
    source_path TEXT NOT NULL,
    summary_path TEXT,
    original_filename TEXT NOT NULL,
    full_text TEXT NOT NULL DEFAULT '',
    page_count INTEGER NOT NULL DEFAULT 0,
    analysis_status TEXT NOT NULL DEFAULT 'pending',
    analysis_error TEXT,
    embedding_status TEXT NOT NULL DEFAULT 'pending',
    embedding_error TEXT,
    llm_provider TEXT,
    llm_model TEXT,
    embedding_model TEXT,
    language TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_domain ON documents(domain);
CREATE INDEX IF NOT EXISTS idx_documents_year ON documents(year);
CREATE INDEX IF NOT EXISTS idx_documents_doi ON documents(doi);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    section TEXT,
    page_start INTEGER,
    page_end INTEGER,
    text TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(doc_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);

CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (chunk_id, model)
);
CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model);

CREATE TABLE IF NOT EXISTS references_table (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ref_index INTEGER NOT NULL,
    raw TEXT NOT NULL,
    doi TEXT,
    target_doc_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
    resolved_by TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(source_doc_id, ref_index)
);
CREATE INDEX IF NOT EXISTS idx_refs_source ON references_table(source_doc_id);
CREATE INDEX IF NOT EXISTS idx_refs_target ON references_table(target_doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    title,
    authors,
    abstract,
    body,
    tags,
    tokenize = 'trigram'
);
"""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _json_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return [value] if value.strip() else []
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    return []


def _json_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def decode_document(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    data = dict(row)
    data["authors"] = _json_list(data.get("authors"))
    data["tags"] = _json_list(data.get("tags"))
    data["extraction"] = _json_dict(data.get("extraction_json"))
    data.pop("extraction_json", None)
    return data


class Database:
    """Single-file SQLite repository.

    Each public method opens a connection unless an explicit connection is
    supplied.  This keeps the class safe to use from Streamlit reruns without
    sharing a connection across threads.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.DatabaseError:
            pass
        return conn

    @contextmanager
    def connection(self, conn: sqlite3.Connection | None = None) -> Iterator[sqlite3.Connection]:
        if conn is not None:
            yield conn
            return
        new_conn = self.connect()
        try:
            yield new_conn
            new_conn.commit()
        except Exception:
            new_conn.rollback()
            raise
        finally:
            new_conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.transaction() as conn:
            conn.executescript(SCHEMA)
            conn.execute(
                "INSERT OR IGNORE INTO schema_meta(key, value) VALUES('schema_version', ?)",
                (SCHEMA_VERSION,),
            )
            conn.execute(
                "INSERT INTO schema_meta(key, value) VALUES('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (SCHEMA_VERSION,),
            )

    # ------------------------------------------------------------------ documents
    def get_document(self, doc_id: int, conn: sqlite3.Connection | None = None) -> dict[str, Any] | None:
        with self.connection(conn) as c:
            row = c.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return decode_document(row) if row else None

    def get_document_by_sha(self, sha256: str, conn: sqlite3.Connection | None = None) -> dict[str, Any] | None:
        with self.connection(conn) as c:
            row = c.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
            return decode_document(row) if row else None

    def get_documents_by_ids(
        self,
        doc_ids: Iterable[int],
        conn: sqlite3.Connection | None = None,
    ) -> dict[int, dict[str, Any]]:
        ids = [int(doc_id) for doc_id in dict.fromkeys(doc_ids)]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self.connection(conn) as c:
            rows = c.execute(
                f"SELECT id, title, authors, year, venue, doi, abstract, domain, tags, "
                f"summary_path, analysis_status, embedding_status, created_at, updated_at "
                f"FROM documents WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        return {int(row["id"]): decode_document(row) for row in rows}

    def list_documents(
        self,
        *,
        domain: str | None = None,
        limit: int = 200,
        offset: int = 0,
        include_full_text: bool = False,
        conn: sqlite3.Connection | None = None,
    ) -> list[dict[str, Any]]:
        columns = "*" if include_full_text else (
            "id, sha256, title, authors, year, venue, doi, abstract, domain, tags, "
            "summary_path, original_filename, page_count, analysis_status, analysis_error, "
            "embedding_status, embedding_error, llm_provider, llm_model, embedding_model, "
            "language, created_at, updated_at"
        )
        query = f"SELECT {columns} FROM documents"
        params: list[Any] = []
        if domain:
            query += " WHERE domain = ?"
            params.append(domain)
        query += " ORDER BY COALESCE(year, 0) DESC, id DESC LIMIT ? OFFSET ?"
        params.extend([int(limit), int(offset)])
        with self.connection(conn) as c:
            rows = c.execute(query, params).fetchall()
        return [decode_document(row) for row in rows]

    def list_domains(self, conn: sqlite3.Connection | None = None) -> list[str]:
        with self.connection(conn) as c:
            rows = c.execute(
                "SELECT DISTINCT domain FROM documents WHERE domain IS NOT NULL AND domain <> '' "
                "ORDER BY domain"
            ).fetchall()
        return [str(row[0]) for row in rows]

    def insert_document(self, record: dict[str, Any], conn: sqlite3.Connection | None = None) -> int:
        now = utc_now()
        payload = {
            "sha256": record["sha256"],
            "title": record.get("title") or "Untitled",
            "authors": json.dumps(record.get("authors", []), ensure_ascii=False),
            "year": record.get("year"),
            "venue": record.get("venue"),
            "doi": record.get("doi"),
            "abstract": record.get("abstract") or "",
            "domain": record.get("domain"),
            "tags": json.dumps(record.get("tags", []), ensure_ascii=False),
            "summary_markdown": record.get("summary_markdown") or "",
            "extraction_json": json.dumps(record.get("extraction", {}), ensure_ascii=False),
            "source_path": record["source_path"],
            "summary_path": record.get("summary_path"),
            "original_filename": record.get("original_filename") or "",
            "full_text": record.get("full_text") or "",
            "page_count": int(record.get("page_count") or 0),
            "analysis_status": record.get("analysis_status") or "pending",
            "analysis_error": record.get("analysis_error"),
            "embedding_status": record.get("embedding_status") or "pending",
            "embedding_error": record.get("embedding_error"),
            "llm_provider": record.get("llm_provider"),
            "llm_model": record.get("llm_model"),
            "embedding_model": record.get("embedding_model"),
            "language": record.get("language"),
            "created_at": now,
            "updated_at": now,
        }
        columns = ", ".join(payload)
        placeholders = ", ".join(f":{key}" for key in payload)
        with self.connection(conn) as c:
            cursor = c.execute(f"INSERT INTO documents ({columns}) VALUES ({placeholders})", payload)
            return int(cursor.lastrowid)

    def update_document(
        self,
        doc_id: int,
        fields: dict[str, Any],
        conn: sqlite3.Connection | None = None,
    ) -> None:
        allowed = {
            "title", "authors", "year", "venue", "doi", "abstract", "domain", "tags",
            "summary_markdown", "extraction", "extraction_json", "source_path", "summary_path",
            "original_filename", "full_text", "page_count", "analysis_status",
            "analysis_error", "embedding_status", "embedding_error", "llm_provider",
            "llm_model", "embedding_model", "language", "sha256",
        }
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError(f"Unsupported document fields: {', '.join(sorted(unknown))}")
        if not fields:
            return
        data = dict(fields)
        for key in ("authors", "tags", "extraction"):
            if key in data:
                json_key = "extraction_json" if key == "extraction" else key
                data[json_key] = json.dumps(data.pop(key), ensure_ascii=False)
        data["updated_at"] = utc_now()
        assignments = ", ".join(f"{key} = :{key}" for key in data)
        data["id"] = doc_id
        with self.connection(conn) as c:
            c.execute(f"UPDATE documents SET {assignments} WHERE id = :id", data)

    def delete_document(self, doc_id: int, conn: sqlite3.Connection | None = None) -> None:
        with self.connection(conn) as c:
            c.execute("DELETE FROM documents_fts WHERE rowid = ?", (doc_id,))
            c.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def documents_for_resolution(self, conn: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
        with self.connection(conn) as c:
            rows = c.execute("SELECT id, title, doi, year, authors FROM documents").fetchall()
        return [dict(row) for row in rows]

    def finish_embedding(
        self,
        doc_id: int,
        status: str,
        error: str | None,
        model: str | None,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        self.update_document(
            doc_id,
            {"embedding_status": status, "embedding_error": error, "embedding_model": model},
            conn=conn,
        )

    # --------------------------------------------------------------------- chunks
    def replace_chunks(
        self,
        doc_id: int,
        chunks: Iterable[Chunk],
        conn: sqlite3.Connection | None = None,
    ) -> list[int]:
        now = utc_now()
        ids: list[int] = []
        with self.connection(conn) as c:
            c.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            for chunk in chunks:
                cursor = c.execute(
                    "INSERT INTO chunks(doc_id, chunk_index, section, page_start, page_end, text, "
                    "char_count, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        doc_id,
                        chunk.chunk_index,
                        chunk.section,
                        chunk.page_start,
                        chunk.page_end,
                        chunk.text,
                        len(chunk.text),
                        now,
                    ),
                )
                ids.append(int(cursor.lastrowid))
        return ids

    def get_chunks(self, doc_id: int, conn: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
        with self.connection(conn) as c:
            rows = c.execute(
                "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index", (doc_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def count_chunks(self, conn: sqlite3.Connection | None = None) -> int:
        with self.connection(conn) as c:
            return int(c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def chunk_doc_ids(self, chunk_ids: Iterable[int]) -> dict[int, int]:
        ids = [int(chunk_id) for chunk_id in dict.fromkeys(chunk_ids)]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self.connection() as c:
            rows = c.execute(
                f"SELECT id, doc_id FROM chunks WHERE id IN ({placeholders})", ids
            ).fetchall()
        return {int(row["id"]): int(row["doc_id"]) for row in rows}

    def chunks_by_ids(self, chunk_ids: Iterable[int]) -> dict[int, dict[str, Any]]:
        ids = [int(chunk_id) for chunk_id in dict.fromkeys(chunk_ids)]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self.connection() as c:
            rows = c.execute(
                f"SELECT id, doc_id, chunk_index, section, page_start, page_end, text "
                f"FROM chunks WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        return {int(row["id"]): dict(row) for row in rows}

    def iter_embedding_jobs(self, model: str | None = None) -> Iterator[dict[str, Any]]:
        """Yield documents with their chunks, optionally only for one vector model."""

        query = (
            "SELECT d.id AS doc_id, c.id AS chunk_id, c.chunk_index, c.text, c.section, "
            "d.title, d.abstract, d.domain, d.year "
            "FROM chunks c JOIN documents d ON d.id = c.doc_id "
        )
        params: list[Any] = []
        if model:
            query += (
                "WHERE NOT EXISTS (SELECT 1 FROM embeddings e "
                "WHERE e.chunk_id = c.id AND e.model = ?) "
            )
            params.append(model)
        query += "ORDER BY d.id, c.chunk_index"
        conn = self.connect()
        try:
            for row in conn.execute(query, params):
                yield dict(row)
        finally:
            conn.close()

    # ------------------------------------------------------------------ embeddings
    def clear_embeddings(self, doc_id: int, conn: sqlite3.Connection | None = None) -> None:
        with self.connection(conn) as c:
            c.execute(
                "DELETE FROM embeddings WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?)",
                (doc_id,),
            )

    def store_embeddings(
        self,
        doc_id: int,
        rows: list[tuple[int, int, bytes]],
        model: str,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        now = utc_now()
        with self.connection(conn) as c:
            c.execute(
                "DELETE FROM embeddings WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id = ?)",
                (doc_id,),
            )
            c.executemany(
                "INSERT INTO embeddings(chunk_id, model, dim, vector, created_at) VALUES (?, ?, ?, ?, ?)",
                [(chunk_id, model, dim, vector, now) for chunk_id, dim, vector in rows],
            )

    def embedding_signature(self, model: str) -> tuple[int, int, str]:
        with self.connection() as c:
            row = c.execute(
                "SELECT COUNT(*), COALESCE(SUM(chunk_id), 0), COALESCE(MAX(created_at), '') "
                "FROM embeddings WHERE model = ?",
                (model,),
            ).fetchone()
        return int(row[0]), int(row[1]), str(row[2])

    def fetch_embeddings(
        self,
        model: str,
        *,
        domain: str | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
        doc_ids: list[int] | None = None,
    ) -> tuple[list[int], list[int], list[bytes], list[int]]:
        query = (
            "SELECT e.chunk_id, c.doc_id, e.vector, e.dim "
            "FROM embeddings e JOIN chunks c ON c.id = e.chunk_id "
            "JOIN documents d ON d.id = c.doc_id WHERE e.model = ?"
        )
        params: list[Any] = [model]
        if domain:
            query += " AND d.domain = ?"
            params.append(domain)
        if year_from is not None:
            query += " AND d.year >= ?"
            params.append(year_from)
        if year_to is not None:
            query += " AND d.year <= ?"
            params.append(year_to)
        if doc_ids:
            placeholders = ",".join("?" for _ in doc_ids)
            query += f" AND d.id IN ({placeholders})"
            params.extend(doc_ids)
        query += " ORDER BY e.chunk_id"
        with self.connection() as c:
            rows = c.execute(query, params).fetchall()
        return (
            [int(row["chunk_id"]) for row in rows],
            [int(row["doc_id"]) for row in rows],
            [bytes(row["vector"]) for row in rows],
            [int(row["dim"]) for row in rows],
        )

    def embedding_models(self) -> list[dict[str, Any]]:
        with self.connection() as c:
            rows = c.execute(
                "SELECT model, COUNT(*) AS n, MAX(created_at) AS newest "
                "FROM embeddings GROUP BY model ORDER BY n DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------ references
    def replace_references(
        self,
        doc_id: int,
        references: list[dict[str, Any]],
        conn: sqlite3.Connection | None = None,
    ) -> None:
        now = utc_now()
        with self.connection(conn) as c:
            c.execute("DELETE FROM references_table WHERE source_doc_id = ?", (doc_id,))
            c.executemany(
                "INSERT INTO references_table(source_doc_id, ref_index, raw, doi, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                [
                    (doc_id, int(index), str(item.get("raw") or ""), item.get("doi"), now)
                    for index, item in enumerate(references)
                ],
            )

    def references_for(self, doc_id: int, conn: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
        with self.connection(conn) as c:
            rows = c.execute(
                "SELECT * FROM references_table WHERE source_doc_id = ? ORDER BY ref_index",
                (doc_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def unresolved_references(self, conn: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
        with self.connection(conn) as c:
            rows = c.execute(
                "SELECT r.*, d.title AS source_title FROM references_table r "
                "JOIN documents d ON d.id = r.source_doc_id "
                "WHERE r.target_doc_id IS NULL ORDER BY r.source_doc_id, r.ref_index"
            ).fetchall()
        return [dict(row) for row in rows]

    def citation_edges(self, conn: sqlite3.Connection | None = None) -> list[dict[str, Any]]:
        with self.connection(conn) as c:
            rows = c.execute(
                "SELECT r.source_doc_id, r.target_doc_id, r.resolved_by "
                "FROM references_table r "
                "WHERE r.target_doc_id IS NOT NULL AND r.target_doc_id <> r.source_doc_id "
                "ORDER BY r.source_doc_id, r.ref_index"
            ).fetchall()
        return [dict(row) for row in rows]

    def set_reference_target(
        self,
        ref_id: int,
        target_doc_id: int | None,
        resolved_by: str | None,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        with self.connection(conn) as c:
            c.execute(
                "UPDATE references_table SET target_doc_id = ?, resolved_by = ? WHERE id = ?",
                (target_doc_id, resolved_by, ref_id),
            )

    # ------------------------------------------------------------------------ FTS
    @staticmethod
    def fts_row_from_document(
        document: dict[str, Any],
        index_full_text: bool,
        body_text: str = "",
    ) -> tuple[str, ...]:
        body = document.get("summary_markdown") or ""
        if index_full_text:
            body = f"{body}\n\n{body_text}"
        return (
            document.get("title") or "",
            "; ".join(document.get("authors") or []),
            document.get("abstract") or "",
            body,
            ", ".join(document.get("tags") or []),
        )

    def refresh_fts(
        self,
        doc_id: int,
        *,
        index_full_text: bool,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        with self.connection(conn) as c:
            row = c.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if row is None:
                raise ValueError(f"Document {doc_id} does not exist")
            document = decode_document(row)
            body_text = ""
            if index_full_text:
                chunk_rows = c.execute(
                    "SELECT text FROM chunks WHERE doc_id = ? ORDER BY chunk_index", (doc_id,)
                ).fetchall()
                body_text = "\n\n".join(str(item["text"]) for item in chunk_rows)
                if not body_text:
                    body_text = str(document.get("full_text") or "")
            fts = self.fts_row_from_document(document, index_full_text, body_text)
            c.execute("DELETE FROM documents_fts WHERE rowid = ?", (doc_id,))
            c.execute(
                "INSERT INTO documents_fts(rowid, title, authors, abstract, body, tags) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (doc_id, *fts),
            )

    def rebuild_fts(self, *, index_full_text: bool) -> int:
        with self.transaction() as conn:
            conn.execute("DELETE FROM documents_fts")
            rows = conn.execute("SELECT * FROM documents ORDER BY id").fetchall()
            count = 0
            for row in rows:
                document = decode_document(row)
                body_text = ""
                if index_full_text:
                    chunk_rows = conn.execute(
                        "SELECT text FROM chunks WHERE doc_id = ? ORDER BY chunk_index",
                        (document["id"],),
                    ).fetchall()
                    body_text = "\n\n".join(str(item["text"]) for item in chunk_rows)
                    if not body_text:
                        body_text = str(document.get("full_text") or "")
                fts = self.fts_row_from_document(document, index_full_text, body_text)
                conn.execute(
                    "INSERT INTO documents_fts(rowid, title, authors, abstract, body, tags) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (document["id"], *fts),
                )
                count += 1
        return count

    # ---------------------------------------------------------------------- stats
    def stats(self, conn: sqlite3.Connection | None = None) -> dict[str, Any]:
        with self.connection(conn) as c:
            docs = int(c.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            chunks = int(c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            refs = int(c.execute("SELECT COUNT(*) FROM references_table").fetchone()[0])
            edges = int(
                c.execute(
                    "SELECT COUNT(*) FROM references_table "
                    "WHERE target_doc_id IS NOT NULL AND target_doc_id <> source_doc_id"
                ).fetchone()[0]
            )
            domains = int(
                c.execute("SELECT COUNT(DISTINCT domain) FROM documents WHERE domain IS NOT NULL").fetchone()[0]
            )
            models = c.execute(
                "SELECT model, COUNT(*) AS n FROM embeddings GROUP BY model ORDER BY n DESC"
            ).fetchall()
        return {
            "documents": docs,
            "chunks": chunks,
            "references": refs,
            "internal_citations": edges,
            "domains": domains,
            "embedding_models": [dict(row) for row in models],
        }
