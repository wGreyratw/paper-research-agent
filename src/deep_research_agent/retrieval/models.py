"""检索的配置、接口和结果。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

import numpy as np


class SearchMode(str, Enum):
    """不同检索组合。除默认方案外，其余用于消融实验。"""

    BM25 = "bm25"
    VECTOR = "vector"
    RRF = "rrf"
    BM25_RERANK = "bm25_rerank"
    VECTOR_RERANK = "vector_rerank"
    RRF_RERANK = "rrf_rerank"


class Encoder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """返回 L2 归一化后的向量，形状为 (n, dim)。"""
        ...


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]:
        ...


@dataclass(frozen=True)
class RetrievalConfig:
    """候选数是初始值，用检索评测调整。"""

    bm25_candidates: int = 20
    vector_candidates: int = 20
    rerank_candidates: int = 15
    default_top_k: int = 5
    max_top_k: int = 10
    rrf_k: int = 60
    excerpt_chars: int = 320


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    rank: int
    score: float
    section_title: str
    section_path: list[str]
    page_start: int
    page_end: int
    kind: str
    excerpt: str
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class SearchResult:
    query: str
    mode: SearchMode
    hits: list[SearchHit] = field(default_factory=list)
    filter_relaxed: bool = False
    """章节过滤后没有内容，已自动放宽到整篇论文。"""
    section: str | None = None
