"""Semantic vector search backed by optional FAISS with exact NumPy fallback."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Settings
from .db import Database

logger = logging.getLogger(__name__)


@dataclass
class VectorHit:
    chunk_id: int
    doc_id: int
    score: float


def faiss_available() -> bool:
    try:
        import faiss  # noqa: F401
    except ImportError:
        return False
    return True


def _safe_name(value: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:60]
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
    return f"{stem}-{digest}"


class VectorIndex:
    def __init__(self, db: Database, settings: Settings):
        self.db = db
        self.settings = settings
        self._cache: dict[str, tuple[tuple[int, int, str], object, int]] = {}
        self._warned_no_faiss = False

    # ------------------------------------------------------------------ public
    def search(
        self,
        query_vector: np.ndarray,
        model: str,
        limit: int,
        *,
        domain: str | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> list[VectorHit]:
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query))
        if not query.size or norm == 0:
            return []
        query = query / norm
        filtered = bool(domain or year_from is not None or year_to is not None)
        if (
            not filtered
            and self.settings.retrieval.use_faiss
            and self._faiss_paths(model) is not None
        ):
            try:
                hits = self._search_faiss(query, model, limit)
                if hits is not None:
                    return hits
            except Exception as exc:  # noqa: BLE001  # pragma: no cover - optional native library
                logger.warning("FAISS 检索失败，回退到 NumPy 精确检索：%s", exc)
        return self._search_numpy(
            query,
            model,
            limit,
            domain=domain,
            year_from=year_from,
            year_to=year_to,
        )

    # ------------------------------------------------------------------- NumPy
    def _search_numpy(
        self,
        query: np.ndarray,
        model: str,
        limit: int,
        *,
        domain: str | None,
        year_from: int | None,
        year_to: int | None,
    ) -> list[VectorHit]:
        chunk_ids, doc_ids, blobs, dims = self.db.fetch_embeddings(
            model,
            domain=domain,
            year_from=year_from,
            year_to=year_to,
        )
        if not chunk_ids:
            return []
        usable: list[int] = []
        vectors: list[np.ndarray] = []
        for index, (blob, dim) in enumerate(zip(blobs, dims)):
            if dim != query.size:
                continue
            vector = np.frombuffer(blob, dtype=np.float32)
            if vector.size != dim:
                continue
            usable.append(index)
            vectors.append(vector)
        if not vectors:
            return []
        matrix = np.vstack(vectors)
        scores = matrix @ query
        k = min(int(limit), len(scores))
        if k <= 0:
            return []
        best = np.argpartition(scores, -k)[-k:]
        best = best[np.argsort(scores[best])[::-1]]
        return [
            VectorHit(
                chunk_id=int(chunk_ids[usable[int(position)]]),
                doc_id=int(doc_ids[usable[int(position)]]),
                score=float(scores[int(position)]),
            )
            for position in best
        ]

    # ------------------------------------------------------------------- FAISS
    def _faiss_paths(self, model: str) -> tuple[Path, Path] | None:
        if not faiss_available():
            if not self._warned_no_faiss:
                logger.info("faiss-cpu 未安装，语义检索使用 NumPy 精确计算。")
                self._warned_no_faiss = True
            return None
        directory = self.settings.index_dir
        directory.mkdir(parents=True, exist_ok=True)
        name = _safe_name(model)
        return directory / f"vectors-{name}.faiss", directory / f"vectors-{name}.json"

    def _load_or_build_faiss(self, model: str):
        import faiss

        paths = self._faiss_paths(model)
        if paths is None:
            return None
        index_path, meta_path = paths
        signature = self.db.embedding_signature(model)
        if signature[0] == 0:
            return None
        cached = self._cache.get(model)
        if cached and cached[0] == signature:
            return cached[1], cached[2]

        index = None
        if index_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if tuple(meta.get("signature", [])) == signature:
                    index = faiss.read_index(str(index_path))
                    if index.ntotal != signature[0]:
                        index = None
            except (OSError, json.JSONDecodeError, RuntimeError):
                index = None

        if index is None:
            chunk_ids, _doc_ids, blobs, dims = self.db.fetch_embeddings(model)
            if not chunk_ids:
                return None
            if len(set(dims)) != 1:
                raise RuntimeError("同一个 embedding 模型存在多个维度，无法建立 FAISS 索引。")
            dim = dims[0]
            matrix = np.vstack([np.frombuffer(blob, dtype=np.float32) for blob in blobs])
            index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
            index.add_with_ids(matrix, np.asarray(chunk_ids, dtype=np.int64))
            try:
                faiss.write_index(index, str(index_path))
                meta_path.write_text(
                    json.dumps(
                        {"model": model, "dim": dim, "signature": list(signature)},
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            except OSError as exc:
                logger.warning("FAISS 索引落盘失败（仍使用内存索引）：%s", exc)

        self._cache[model] = (signature, index, int(index.d))
        return index, int(index.d)

    def _search_faiss(self, query: np.ndarray, model: str, limit: int) -> list[VectorHit] | None:
        loaded = self._load_or_build_faiss(model)
        if loaded is None:
            return []
        index, dim = loaded
        if query.size != dim:
            return None
        k = min(int(limit), int(index.ntotal))
        if k <= 0:
            return []
        distances, labels = index.search(query.reshape(1, -1), k)
        chunk_ids = [int(label) for label in labels[0] if int(label) >= 0]
        doc_map = self.db.chunk_doc_ids(chunk_ids)
        hits: list[VectorHit] = []
        for label, distance in zip(labels[0], distances[0]):
            chunk_id = int(label)
            if chunk_id < 0 or chunk_id not in doc_map:
                continue
            hits.append(VectorHit(chunk_id=chunk_id, doc_id=doc_map[chunk_id], score=float(distance)))
        return hits

    def invalidate(self, model: str | None = None) -> None:
        if model is None:
            self._cache.clear()
        else:
            self._cache.pop(model, None)
