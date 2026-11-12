"""向量索引：结果缓存在磁盘，运行时载入内存做精确相似度计算。"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .models import Encoder

EMBEDDINGS_FILE = "embeddings.npy"
METADATA_FILE = "metadata.json"


def fingerprint(encoder_name: str, ids: list[str], texts: list[str]) -> str:
    digest = hashlib.sha256(encoder_name.encode("utf-8"))
    for identifier, text in zip(ids, texts):
        digest.update(b"\0")
        digest.update(identifier.encode("utf-8"))
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()


class VectorIndex:
    def __init__(self, ids: list[str], matrix: np.ndarray, encoder: Encoder, cache_hit: bool = False) -> None:
        if matrix.shape[0] != len(ids):
            raise ValueError("向量数量和 chunk 数量不一致")
        self.ids = ids
        self.matrix = matrix
        self.encoder = encoder
        self.cache_hit = cache_hit

    @classmethod
    def build(cls, ids: list[str], texts: list[str], encoder: Encoder, cache_dir: str | Path | None = None) -> "VectorIndex":
        expected = fingerprint(encoder.name, ids, texts)
        directory = Path(cache_dir) if cache_dir else None
        if directory is not None:
            cached = cls._load(directory, expected, len(ids))
            if cached is not None:
                return cls(ids, cached, encoder, cache_hit=True)

        matrix = encoder.encode(texts) if texts else np.zeros((0, 1), dtype=np.float32)
        matrix = np.asarray(matrix, dtype=np.float32)
        if directory is not None:
            cls._save(directory, matrix, encoder.name, expected, ids)
        return cls(ids, matrix, encoder)

    @staticmethod
    def _load(directory: Path, expected: str, count: int) -> np.ndarray | None:
        try:
            metadata = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))
            if metadata.get("fingerprint") != expected:
                return None
            matrix = np.load(directory / EMBEDDINGS_FILE)
        except (OSError, ValueError):
            return None  # 缓存缺失或损坏时重新计算
        return matrix if matrix.ndim == 2 and matrix.shape[0] == count else None

    @staticmethod
    def _save(directory: Path, matrix: np.ndarray, encoder_name: str, expected: str, ids: list[str]) -> None:
        """先写临时文件再替换，避免中途失败留下不完整的缓存。"""
        directory.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(dir=directory, suffix=".npy")
        with os.fdopen(descriptor, "wb") as stream:
            np.save(stream, matrix)
        os.replace(temporary, directory / EMBEDDINGS_FILE)
        metadata = {"encoder": encoder_name, "fingerprint": expected, "chunk_ids": ids, "dimension": int(matrix.shape[1])}
        (directory / METADATA_FILE).write_text(json.dumps(metadata, ensure_ascii=False, indent=1), encoding="utf-8")

    def search(self, query: str, top_k: int, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        if not self.ids:
            return []
        query_vector = np.asarray(self.encoder.encode([query]), dtype=np.float32)[0]
        scores = self.matrix @ query_vector
        indices = np.argsort(-scores, kind="stable")
        ranked = [(int(index), float(scores[index])) for index in indices if allowed is None or int(index) in allowed]
        return ranked[:top_k]
