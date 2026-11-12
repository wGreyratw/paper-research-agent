"""单篇论文的检索入口，对应设计文档中的 search_papers 内部链路。"""

from __future__ import annotations

from pathlib import Path

from ..ingest.models import Chunk
from .bm25 import BM25Index
from .fusion import reciprocal_rank_fusion
from .models import Encoder, Reranker, RetrievalConfig, SearchHit, SearchMode, SearchResult
from .vector_index import VectorIndex


def index_text(chunk: Chunk) -> str:
    """建索引用的文本：带上章节标题，让“实验结果”这类查询也能命中标题。"""
    return f"{chunk.section_title}\n{chunk.text}"


class PaperRetriever:
    """只检索一篇论文，默认排除参考文献等不可检索的内容。"""

    def __init__(
        self,
        chunks: list[Chunk],
        encoder: Encoder,
        reranker: Reranker | None = None,
        config: RetrievalConfig | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.chunks = [chunk for chunk in chunks if chunk.retrievable]
        self.reranker = reranker
        documents = [index_text(chunk) for chunk in self.chunks]
        self.bm25 = BM25Index(documents)
        self.vectors = VectorIndex.build([chunk.chunk_id for chunk in self.chunks], documents, encoder, cache_dir)

    @property
    def sections(self) -> list[str]:
        """当前论文实际识别到的章节，写入工具说明，避免模型写错章节名。"""
        seen: dict[str, None] = {}
        for chunk in self.chunks:
            for title in chunk.section_path:
                seen.setdefault(title, None)
        return list(seen)

    def search(
        self,
        query: str,
        section: str | None = None,
        top_k: int | None = None,
        mode: SearchMode = SearchMode.RRF_RERANK,
    ) -> SearchResult:
        limit = min(max(top_k or self.config.default_top_k, 1), self.config.max_top_k)
        allowed, relaxed = self._allowed_indices(section)

        for attempt_allowed, attempt_relaxed in ((allowed, relaxed), (None, True)):
            hits = self._search_within(query, attempt_allowed, limit, mode)
            if hits or attempt_allowed is None:
                return SearchResult(query=query, mode=mode, hits=hits, filter_relaxed=attempt_relaxed, section=section)
        return SearchResult(query=query, mode=mode, section=section)

    def _allowed_indices(self, section: str | None) -> tuple[set[int] | None, bool]:
        if not section:
            return None, False
        wanted = section.casefold().strip()
        allowed = {
            index
            for index, chunk in enumerate(self.chunks)
            if any(title.casefold() == wanted for title in chunk.section_path)
        }
        return (allowed, False) if allowed else (None, True)

    def _search_within(self, query: str, allowed: set[int] | None, limit: int, mode: SearchMode) -> list[SearchHit]:
        config = self.config
        uses_bm25 = mode in (SearchMode.BM25, SearchMode.BM25_RERANK, SearchMode.RRF, SearchMode.RRF_RERANK)
        uses_vector = mode in (SearchMode.VECTOR, SearchMode.VECTOR_RERANK, SearchMode.RRF, SearchMode.RRF_RERANK)
        uses_rerank = mode in (SearchMode.BM25_RERANK, SearchMode.VECTOR_RERANK, SearchMode.RRF_RERANK)

        bm25_ranked = self.bm25.search(query, config.bm25_candidates, allowed) if uses_bm25 else []
        vector_ranked = self.vectors.search(query, config.vector_candidates, allowed) if uses_vector else []
        bm25_ranks = {index: rank for rank, (index, _) in enumerate(bm25_ranked, start=1)}
        vector_ranks = {index: rank for rank, (index, _) in enumerate(vector_ranked, start=1)}

        if uses_bm25 and uses_vector:
            fused = reciprocal_rank_fusion(
                [[index for index, _ in bm25_ranked], [index for index, _ in vector_ranked]], k=config.rrf_k
            )
        else:
            fused = bm25_ranked or vector_ranked

        rerank_scores: dict[int, float] = {}
        if uses_rerank and self.reranker is not None and fused:
            candidates = [index for index, _ in fused[: config.rerank_candidates]]
            scores = self.reranker.score(query, [index_text(self.chunks[index]) for index in candidates])
            rerank_scores = dict(zip(candidates, scores))
            fused = sorted(rerank_scores.items(), key=lambda pair: -pair[1])

        return [
            self._make_hit(index, rank, score, bm25_ranks, vector_ranks, rerank_scores)
            for rank, (index, score) in enumerate(fused[:limit], start=1)
        ]

    def _make_hit(self, index, rank, score, bm25_ranks, vector_ranks, rerank_scores) -> SearchHit:
        chunk = self.chunks[index]
        excerpt = chunk.text if len(chunk.text) <= self.config.excerpt_chars else chunk.text[: self.config.excerpt_chars].rstrip() + " ..."
        return SearchHit(
            chunk_id=chunk.chunk_id,
            rank=rank,
            score=float(score),
            section_title=chunk.section_title,
            section_path=chunk.section_path,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            kind=chunk.kind.value,
            excerpt=excerpt,
            bm25_rank=bm25_ranks.get(index),
            vector_rank=vector_ranks.get(index),
            rerank_score=rerank_scores.get(index),
        )
