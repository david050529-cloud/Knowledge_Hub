"""Embedding client with an offline hashing fallback."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable

import numpy as np
from openai import OpenAI

from .config import Settings
from .errors import ConfigError, EmbeddingError
from .privacy import assert_endpoint_allowed

_TOKEN_RE = re.compile(
    r"[a-z0-9]+(?:['-][a-z0-9]+)*|[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]"
)
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]{2,}")
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    index = int.from_bytes(digest[:4], "little") % dim
    sign = 1.0 if digest[4] & 1 else -1.0
    return index, sign


def hash_embedding(text: str, dimension: int = 768) -> np.ndarray:
    """A deterministic, dependency-free lexical hashing vector.

    This is not a replacement for a trained retrieval model.  It exists so the
    whole pipeline and demo mode can run with no network/model downloads.
    """

    vector = np.zeros(dimension, dtype=np.float32)
    lowered = (text or "").lower()
    tokens = _TOKEN_RE.findall(lowered)

    for token in tokens:
        if _CJK_CHAR_RE.fullmatch(token):
            features = [("c", token, 1.0)]
        else:
            features = [("w", token, 1.0)]
            padded = f"<{token}>"
            for width in (3, 4, 5):
                for index in range(max(0, len(padded) - width + 1)):
                    features.append((f"g{width}", padded[index : index + width], 0.25))
        for prefix, feature, weight in features:
            idx, sign = _hash_feature(f"{prefix}:{feature}", dimension)
            vector[idx] += sign * weight

    # CJK bigrams provide more context than isolated characters.
    for run in _CJK_RUN_RE.findall(lowered):
        for index in range(len(run) - 1):
            idx, sign = _hash_feature(f"cb:{run[index:index + 2]}", dimension)
            vector[idx] += sign * 0.7

    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector /= norm
    return vector.astype(np.float32)


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (matrix / norms).astype(np.float32)


class EmbeddingClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        config = settings.embedding
        self.provider = config.provider
        if self.provider == "hashing":
            self.model_name = f"hashing-{config.dimension}"
            self.client = None
            self._dimension = config.dimension
            return

        endpoint = settings.embedding_endpoint
        assert_endpoint_allowed(
            endpoint,
            allow_remote=settings.privacy.allow_remote_embedding,
            purpose="Embedding",
            allow_flag="allow_remote_embedding",
        )
        api_key = settings.api_key(config.api_key_env) or (
            "ollama" if config.provider == "ollama" else "not-needed"
        )
        try:
            self.client = OpenAI(
                api_key=api_key,
                base_url=config.base_url,
                timeout=config.timeout_seconds or None,
                max_retries=config.max_retries,
            )
        except Exception as exc:  # pragma: no cover
            raise EmbeddingError(f"无法初始化 Embedding 客户端：{exc}") from exc
        self.model_name = config.model
        self._dimension = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            raise ConfigError("Embedding 维度尚未确定，请先调用 embed()。")
        return self._dimension

    def embed(self, texts: Iterable[str]) -> list[np.ndarray]:
        batch = [str(text or "") for text in texts]
        if not batch:
            return []
        if self.provider == "hashing":
            return [hash_embedding(text, self._dimension) for text in batch]

        config = self.settings.embedding
        vectors: list[np.ndarray] = []
        for start in range(0, len(batch), config.batch_size):
            part = batch[start : start + config.batch_size]
            try:
                response = self.client.embeddings.create(model=config.model, input=part)
            except Exception as exc:
                raise EmbeddingError(
                    f"Embedding 调用失败（{self.settings.embedding_endpoint.url}）：{exc}"
                ) from exc
            try:
                data = sorted(response.data, key=lambda item: item.index)
                matrix = np.asarray([item.embedding for item in data], dtype=np.float32)
            except (AttributeError, TypeError, ValueError) as exc:
                raise EmbeddingError("Embedding 返回了无法识别的响应结构。") from exc
            if matrix.shape[0] != len(part):
                raise EmbeddingError(
                    f"Embedding 返回数量不匹配：期望 {len(part)}，实际 {matrix.shape[0]}。"
                )
            if matrix.ndim != 2 or matrix.shape[1] == 0:
                raise EmbeddingError("Embedding 返回了空向量。")
            if self._dimension is not None and matrix.shape[1] != self._dimension:
                raise EmbeddingError(
                    f"Embedding 维度在批次之间发生变化：{self._dimension} -> {matrix.shape[1]}。"
                )
            self._dimension = int(matrix.shape[1])
            vectors.extend(_normalize(matrix))

        return vectors
