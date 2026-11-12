"""基于真实论文的回归测试。论文不进入 git，缺失时跳过。"""

import re
from pathlib import Path

import pytest

from deep_research_agent.ingest import ChunkKind, ingest_directory

PAPERS = Path(__file__).resolve().parents[1] / "data" / "papers"

pytestmark = pytest.mark.skipif(len(list(PAPERS.glob("*.pdf"))) < 4, reason="开发论文不存在")


@pytest.fixture(scope="module")
def corpus():
    result = ingest_directory(PAPERS)
    assert not result.failures
    return {paper.paper_id: paper for paper in result.papers}


def test_truncated_sentence_regression(corpus):
    """旧项目在此处切断句子，导致模型把 auxiliary losses 写成 training。"""
    target = "possibly incorporating intermediate auxiliary losses."
    matches = [chunk for chunk in corpus["paper_002"].chunks if target in chunk.text]
    assert len(matches) == 1
    assert matches[0].page_start == 9
    assert matches[0].retrievable


def test_line_break_hyphen_restored_in_real_text(corpus):
    assert any("publicly available Twitter-GMNER dataset" in c.text for c in corpus["paper_002"].chunks)


def test_soft_hyphen_across_blocks_rejoined(corpus):
    """回归：跨块的软连字符断词曾被拆成 `re sults`。"""
    texts = " ".join(chunk.text for chunk in corpus["paper_001"].chunks)
    assert "state-of-the-art results" in texts
    assert "state-of-the-art re sults" not in texts


def test_title_not_taken_from_publisher_header(corpus):
    assert corpus["paper_002"].paper.title == (
        "LLMs as Bridges: Reformulating Grounded Multimodal Named Entity Recognition"
    )


@pytest.mark.parametrize("paper_id", ["paper_001", "paper_003", "paper_004"])
def test_all_toc_headings_found(corpus, paper_id):
    stats = corpus[paper_id].paper.stats
    assert stats.heading_source == "toc"
    assert stats.toc_unmatched == []


def test_layout_headings_for_paper_without_toc(corpus):
    paper = corpus["paper_002"].paper
    assert paper.stats.heading_source == "layout"
    titles = {section.title for section in paper.sections}
    assert {"Abstract", "Introduction", "Methodology", "Experiments", "Conclusion", "References"} <= titles


def test_core_sections_present_in_every_paper(corpus):
    for paper in corpus.values():
        types = {chunk.section_type.value for chunk in paper.chunks}
        assert {"abstract", "introduction", "method", "experiment", "references"} <= types, paper.paper_id


def test_text_chunks_within_limit_and_not_split_by_force(corpus):
    for paper in corpus.values():
        for chunk in paper.chunks:
            if chunk.kind == ChunkKind.TEXT:
                assert len(chunk.text) <= 1000, chunk.chunk_id
            assert not chunk.hard_split, chunk.chunk_id


def test_no_soft_hyphen_or_ligature_left(corpus):
    for paper in corpus.values():
        for chunk in paper.chunks:
            assert "­" not in chunk.text, chunk.chunk_id
            assert not any("ﬀ" <= character <= "ﬄ" for character in chunk.text), chunk.chunk_id


def test_publisher_banner_not_in_body(corpus):
    for paper in corpus.values():
        for chunk in paper.chunks:
            if chunk.retrievable:
                assert "Contents lists available" not in chunk.text, chunk.chunk_id
                assert "Authorized licensed use" not in chunk.text, chunk.chunk_id


def test_real_tables_are_clean(corpus):
    """回归：下标碎片、脚注和期刊页眉曾被当成表格。"""
    for paper in corpus.values():
        for chunk in paper.chunks:
            if chunk.kind == ChunkKind.TABLE:
                assert len(chunk.text) >= 40, chunk.chunk_id
                assert not chunk.text.startswith(("1Here", "2 https", "4Furthermore")), chunk.chunk_id
                assert "https://" not in chunk.text.split("\n")[0], chunk.chunk_id


def test_acl_tables_have_caption_first_and_right_content(corpus):
    """回归：ACL 的表格标题在下方，内容不能错归到上一张表。"""
    tables = [chunk for chunk in corpus["paper_002"].chunks if chunk.kind == ChunkKind.TABLE]
    table2 = next(chunk for chunk in tables if chunk.text.startswith("Table 2:"))
    assert "RiVEG" in table2.text
    assert "HBiLSTM" in table2.text


def test_every_referenced_table_has_a_retrievable_chunk(corpus):
    """回归：Table 9、10 曾被排在参考文献之后，变成不可检索。"""
    pattern = r"(?:Table|TABLE)\s+(\d+|[IVXL]+)\b"
    for paper in corpus.values():
        body = " ".join(chunk.text for chunk in paper.chunks if chunk.retrievable and chunk.kind == ChunkKind.TEXT)
        referenced = set(re.findall(pattern, body))
        available = {
            match.group(1)
            for chunk in paper.chunks
            if chunk.kind == ChunkKind.TABLE and chunk.retrievable
            for match in [re.match(pattern, chunk.text)]
            if match
        }
        assert referenced <= available, (paper.paper_id, referenced - available)


def test_references_contain_no_table_content(corpus):
    for paper in corpus.values():
        for chunk in paper.chunks:
            if chunk.section_type.value == "references":
                assert "Pre Rec F1" not in chunk.text, chunk.chunk_id


def test_float_tables_do_not_absorb_references(corpus):
    """回归：Table 10 曾吞掉下一栏接续的参考文献。"""
    chunks = corpus["paper_001"].chunks
    table10 = [chunk for chunk in chunks if chunk.kind == ChunkKind.TABLE and chunk.text.startswith("Table 10")]
    assert len(table10) == 1
    assert "DMCAF" in table10[0].text and "MRC framework" not in table10[0].text
    references = " ".join(chunk.text for chunk in chunks if chunk.section_type.value == "references")
    assert "MRC framework" in references


def test_no_table_contains_citation_entries(corpus):
    for paper in corpus.values():
        for chunk in paper.chunks:
            if chunk.kind == ChunkKind.TABLE:
                assert len(re.findall(r"\b(?:arXiv|Proceedings|pp\.)", chunk.text)) < 2, chunk.chunk_id


HOLDOUT = PAPERS.parent / "holdout"


@pytest.mark.skipif(len(list(HOLDOUT.glob("*.pdf"))) < 3, reason="留出论文不存在")
def test_holdout_structure_regressions():
    """回归：水印被当标题、AAAI 全篇归到 Abstract、`Abstract.` 没被识别。"""
    result = ingest_directory(HOLDOUT)
    assert not result.failures
    papers = {paper.paper_id: paper for paper in result.papers}
    assert papers["paper_001"].paper.title.startswith("Chain-of-Thought Prompt Distillation")
    assert papers["paper_002"].paper.title.startswith("Multi-Grained Query-Guided Set Prediction Network")
    for paper in papers.values():
        types = {chunk.section_type.value for chunk in paper.chunks}
        assert {"abstract", "introduction", "method", "experiment", "conclusion", "references"} <= types, paper.paper_id
        assert not any(chunk.retrievable for chunk in paper.chunks if chunk.section_type.value == "references")
    abstract = [chunk for chunk in papers["paper_003"].chunks if chunk.section_type.value == "abstract"]
    assert abstract and all(chunk.retrievable for chunk in abstract)


def test_tables_with_scores_are_retrievable(corpus):
    for paper in corpus.values():
        tables = [chunk for chunk in paper.chunks if chunk.kind == ChunkKind.TABLE and chunk.retrievable]
        assert tables, paper.paper_id
    assert any("DMCAF" in chunk.text and chunk.kind == ChunkKind.TABLE for chunk in corpus["paper_001"].chunks)
