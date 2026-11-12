"""本地运行的 Embedding 和 Cross-Encoder 模型。

导入 torch 很慢，所以放在单独的模块，并且在首次使用时才加载模型。
"""

from __future__ import annotations

import threading

import numpy as np

DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# 只加载一次；多个循环共享同一个模型时用锁保证调用安全
_load_lock = threading.Lock()


class SentenceTransformerEncoder:
    def __init__(self, model_name: str = DEFAULT_ENCODER, batch_size: int = 32) -> None:
        self.name = model_name
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        with _load_lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.name)
        return self._model

    @property
    def max_seq_length(self) -> int:
        return int(self.model.max_seq_length)

    def token_count(self, text: str) -> int:
        """不截断时的词元数，用来检查 chunk 是否超过模型上限。"""
        return len(self.model.tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"])

    def encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            return self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER, batch_size: int = 16) -> None:
        self.name = model_name
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        with _load_lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.name)
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        with self._lock:
            scores = self.model.predict(
                [(query, text) for text in texts], batch_size=self.batch_size, show_progress_bar=False
            )
        return [float(score) for score in scores]
