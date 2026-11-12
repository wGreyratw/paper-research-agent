"""用确定性的假模型测试检索逻辑，不加载真实模型。"""

import json

import numpy as np
import pytest

from deep_research_agent.ingest.models import Chunk, ChunkKind, SectionType
from deep_research_agent.retrieval import (
    BM25Index,
    PaperRetriever,
    RetrievalConfig,
    SearchMode,
    VectorIndex,
    reciprocal_rank_fusion,
    tokenize,
)


class FakeEncoder:
    """按预设关键词生成向量，让向量检索和 BM25 的结果可以不同。"""

    name = "fake-encoder"
    AXES = ["dataset", "metric", "future", "method"]

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        vectors = np.array(
            [[1.0 if axis in text.casefold() else 0.0 for axis in self.AXES] + [0.01] for text in texts],
            dtype=np.float32,
        )
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class FakeReranker:
    name = "fake-reranker"

    def __init__(self, preferred):
        self.preferred = preferred
        self.seen = []

    def score(self, query, texts):
        self.seen = list(texts)
        return [10.0 if self.preferred in text else -float(index) for index, text in enumerate(texts)]


def chunk(number, text, section="Method", path=None, retrievable=True, kind=ChunkKind.TEXT):
    return Chunk(
        chunk_id=f"p_c{number:04d}",
        paper_id="p",
        doc_id="d",
        order=number,
        kind=kind,
        text=text,
        section_title=section,
        section_path=path or [section],
        section_type=SectionType.METHOD,
        page_start=number,
        page_end=number,
        retrievable=retrievable,
    )


@pytest.fixture
def chunks():
    return [
        chunk(1, "We propose an encoder method for entity recognition.", "Method"),
        chunk(2, "The Twitter-GMNER dataset has 10000 tweets.", "Datasets", ["Experiments", "Datasets"]),
        chunk(3, "Our metric is the F1 score on the test set.", "Metrics", ["Experiments", "Metrics"]),
        chunk(4, "In future work we explore auxiliary losses.", "Conclusion"),
        chunk(5, "[1] A dataset citation in the references.", "References", retrievable=False),
    ]


def test_tokenize_keeps_compound_and_parts():
    tokens = tokenize("The Twitter-GMNER dataset")
    assert "twitter-gmner" in tokens and "twitter" in tokens and "gmner" in tokens and "dataset" in tokens
    assert "the" not in tokens


def test_bm25_ranks_rare_term_higher():
    index = BM25Index(["alpha common", "beta common", "common common"])
    results = index.search("alpha", top_k=3)
    assert [position for position, _ in results] == [0]


def test_bm25_excludes_documents_without_any_term():
    assert BM25Index(["alpha", "beta"]).search("gamma", top_k=5) == []


def test_bm25_prefers_shorter_document_for_same_frequency():
    index = BM25Index(["alpha " + "filler " * 50, "alpha filler", "other words here"])
    assert index.search("alpha", top_k=2)[0][0] == 1


def test_bm25_respects_allowed_set():
    assert [i for i, _ in BM25Index(["alpha", "alpha"]).search("alpha", 5, allowed={1})] == [1]


def test_bm25_empty_corpus():
    assert BM25Index([]).search("alpha", 5) == []


def test_rrf_matches_documented_example():
    # A: BM25 第 1、向量第 3；C: BM25 第 5、向量第 1；B: 只有 BM25 第 2
    fused = dict(
        reciprocal_rank_fusion([["A", "B", "x", "y", "C"], ["C", "z", "A"]], k=60)
    )
    assert fused["A"] == pytest.approx(1 / 61 + 1 / 63)
    assert fused["C"] == pytest.approx(1 / 65 + 1 / 61)
    assert fused["B"] == pytest.approx(1 / 62)
    assert fused["A"] > fused["C"] > fused["B"]


def test_retriever_excludes_non_retrievable_chunks(chunks):
    retriever = PaperRetriever(chunks, FakeEncoder())
    for mode in (SearchMode.BM25, SearchMode.VECTOR, SearchMode.RRF):
        result = retriever.search("dataset citation references", mode=mode, top_k=5)
        assert all(hit.chunk_id != "p_c0005" for hit in result.hits)


def test_modes_use_expected_sources(chunks):
    retriever = PaperRetriever(chunks, FakeEncoder())
    bm25 = retriever.search("dataset", mode=SearchMode.BM25).hits
    assert bm25[0].chunk_id == "p_c0002" and bm25[0].vector_rank is None and bm25[0].bm25_rank == 1
    vector = retriever.search("dataset", mode=SearchMode.VECTOR).hits
    assert vector[0].chunk_id == "p_c0002" and vector[0].bm25_rank is None and vector[0].vector_rank == 1
    fused = retriever.search("dataset", mode=SearchMode.RRF).hits
    assert fused[0].bm25_rank == 1 and fused[0].vector_rank == 1


def test_rerank_changes_order_and_keeps_score(chunks):
    reranker = FakeReranker("auxiliary losses")
    retriever = PaperRetriever(chunks, FakeEncoder(), reranker)
    hits = retriever.search("dataset", mode=SearchMode.RRF_RERANK).hits
    assert hits[0].chunk_id == "p_c0004"
    assert hits[0].rerank_score == 10.0
    assert hits[0].score == 10.0


def test_rerank_only_sees_limited_candidates(chunks):
    many = [chunk(index, f"dataset item number {index}.") for index in range(1, 41)]
    reranker = FakeReranker("number 1.")
    config = RetrievalConfig(bm25_candidates=20, vector_candidates=20, rerank_candidates=7)
    PaperRetriever(many, FakeEncoder(), reranker, config).search("dataset", mode=SearchMode.RRF_RERANK)
    assert len(reranker.seen) == 7


def test_missing_reranker_falls_back_to_fusion_order(chunks):
    hits = PaperRetriever(chunks, FakeEncoder()).search("dataset", mode=SearchMode.RRF_RERANK).hits
    assert hits[0].chunk_id == "p_c0002"
    assert hits[0].rerank_score is None


def test_section_filter_matches_parent_and_leaf(chunks):
    retriever = PaperRetriever(chunks, FakeEncoder())
    leaf = retriever.search("score tweets", section="metrics", mode=SearchMode.BM25)
    assert [hit.chunk_id for hit in leaf.hits] == ["p_c0003"]
    assert leaf.filter_relaxed is False
    parent = retriever.search("score tweets", section="Experiments", mode=SearchMode.BM25)
    assert {hit.chunk_id for hit in parent.hits} == {"p_c0002", "p_c0003"}


def test_unknown_section_relaxes_filter(chunks):
    result = PaperRetriever(chunks, FakeEncoder()).search("tweets", section="Nope", mode=SearchMode.BM25)
    assert result.filter_relaxed is True
    assert result.hits[0].chunk_id == "p_c0002"


def test_empty_result_in_section_relaxes_filter(chunks):
    result = PaperRetriever(chunks, FakeEncoder()).search("tweets", section="Method", mode=SearchMode.BM25)
    assert result.filter_relaxed is True
    assert result.hits[0].chunk_id == "p_c0002"


def test_top_k_is_limited(chunks):
    retriever = PaperRetriever(chunks, FakeEncoder(), config=RetrievalConfig(max_top_k=2))
    assert len(retriever.search("dataset metric future method", top_k=99, mode=SearchMode.VECTOR).hits) == 2


def test_sections_list_excludes_references(chunks):
    sections = PaperRetriever(chunks, FakeEncoder()).sections
    assert "Experiments" in sections and "Datasets" in sections
    assert "References" not in sections


def test_excerpt_is_truncated(chunks):
    long = [chunk(1, "dataset " + "word " * 200 + "end.")]
    hit = PaperRetriever(long, FakeEncoder(), config=RetrievalConfig(excerpt_chars=50)).search("dataset", mode=SearchMode.BM25).hits[0]
    assert hit.excerpt.endswith("...") and len(hit.excerpt) <= 54


def test_vector_cache_is_reused_and_invalidated(tmp_path):
    encoder = FakeEncoder()
    first = VectorIndex.build(["a", "b"], ["dataset", "metric"], encoder, tmp_path)
    assert first.cache_hit is False and encoder.calls == 1
    assert json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))["chunk_ids"] == ["a", "b"]

    second = VectorIndex.build(["a", "b"], ["dataset", "metric"], encoder, tmp_path)
    assert second.cache_hit is True and encoder.calls == 1
    np.testing.assert_array_equal(first.matrix, second.matrix)

    third = VectorIndex.build(["a", "b"], ["dataset", "changed"], encoder, tmp_path)
    assert third.cache_hit is False and encoder.calls == 2


def test_vector_cache_recovers_from_corruption(tmp_path):
    encoder = FakeEncoder()
    VectorIndex.build(["a"], ["dataset"], encoder, tmp_path)
    (tmp_path / "embeddings.npy").write_bytes(b"not numpy")
    rebuilt = VectorIndex.build(["a"], ["dataset"], encoder, tmp_path)
    assert rebuilt.cache_hit is False and rebuilt.matrix.shape[0] == 1


def test_vector_index_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        VectorIndex(["a", "b"], np.zeros((1, 3)), FakeEncoder())
