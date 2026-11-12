"""用程序生成的 PDF 测试解析规则，不依赖真实论文。"""

import pymupdf
import pytest

from deep_research_agent.ingest import PdfParseError, ingest_directory, parse_pdf
from deep_research_agent.ingest.models import ChunkKind, SectionType
from deep_research_agent.ingest.parser import classify_section

BODY = (
    "This is an ordinary body paragraph that describes the method in detail and it keeps "
    "going for long enough to look like normal academic prose in a paper."
)


class PdfBuilder:
    def __init__(self):
        self.doc = pymupdf.open()

    def page(self, items, header=None):
        page = self.doc.new_page(width=600, height=800)
        if header:
            page.insert_text((60, 25), header, fontsize=8, fontname="helv")
        y = 80.0
        for item in items:
            text, size, font = item if isinstance(item, tuple) else (item, 10, "helv")
            for line in text.split("\n"):
                page.insert_text((60, y), line, fontsize=size, fontname=font)
                y += size * 1.25
            y += size * 2.2
        return page

    def save(self, path, toc=None, title=None):
        if toc:
            self.doc.set_toc(toc)
        if title:
            self.doc.set_metadata({"title": title})
        self.doc.save(path)
        return path


def body_block(lines=4):
    return "\n".join([BODY[:80]] * (lines - 1) + ["The paragraph ends here."])


def texts(paper):
    return [paragraph.text for paragraph in paper.paragraphs]


def test_toc_headings_build_section_tree(tmp_path):
    builder = PdfBuilder()
    builder.page([("Abstract", 10, "hebo"), body_block(), ("1. Introduction", 10, "hebo"), body_block()])
    builder.page([("2. Method", 10, "hebo"), body_block(), ("2.1. Encoder", 10, "hebo"), body_block()])
    path = builder.save(
        tmp_path / "a.pdf",
        toc=[[1, "Introduction", 1], [1, "Method", 2], [2, "Encoder", 2]],
        title="A Sufficiently Long Paper Title",
    )
    paper = parse_pdf(path)

    assert paper.title == "A Sufficiently Long Paper Title"
    assert paper.stats.heading_source == "toc"
    assert paper.stats.toc_matched == 3
    by_title = {section.title: section for section in paper.sections}
    assert by_title["Abstract"].section_type == SectionType.ABSTRACT
    assert by_title["Encoder"].path == ["Method", "Encoder"]
    assert by_title["Encoder"].section_type == SectionType.METHOD


def test_heading_in_same_block_as_body_is_split(tmp_path):
    builder = PdfBuilder()
    page = builder.doc.new_page(width=600, height=800)
    y = 80.0
    for line in ["3.2.1. Attention module", BODY[:80], BODY[:80], BODY[:80], "The paragraph ends here."]:
        page.insert_text((60, y), line, fontsize=10, fontname="helv")
        y += 12
    path = builder.save(tmp_path / "b.pdf", toc=[[1, "Attention module", 1]])
    paper = parse_pdf(path)
    assert paper.sections[-1].title == "Attention module"
    assert texts(paper)[-1].endswith("The paragraph ends here.")
    assert not any("3.2.1" in text for text in texts(paper))


def test_small_figure_label_does_not_match_toc_heading(tmp_path):
    builder = PdfBuilder()
    builder.page([body_block(), ("Encoder", 5, "helv"), body_block()])
    path = builder.save(tmp_path / "c.pdf", toc=[[1, "Encoder", 1]])
    paper = parse_pdf(path)
    assert paper.stats.toc_matched == 0
    assert paper.stats.toc_unmatched == ["Encoder"]


def test_layout_headings_used_without_toc(tmp_path):
    builder = PdfBuilder()
    builder.page([("1 Introduction", 12, "hebo"), body_block(), ("2.1 Task Formulation", 10, "hebo"), body_block()])
    paper = parse_pdf(builder.save(tmp_path / "d.pdf"))
    assert paper.stats.heading_source == "layout"
    levels = {section.title: section.level for section in paper.sections}
    assert levels["Introduction"] == 1
    assert levels["Task Formulation"] == 2


def write_lines(page, y, lines):
    """紧挨着写入多行，让它们落在同一个块里。每项是 (文字, 字号, 字体)。"""
    for text, size, font in lines:
        page.insert_text((60, y), text, fontsize=size, fontname=font)
        y += size * 1.2
    return y + 30


BODY_LINES = [(BODY[:80], 10, "helv")] * 3 + [("The paragraph ends here.", 10, "helv")]


def test_arxiv_stamp_is_not_the_title(tmp_path):
    """回归：元数据没有标题时，竖排水印因字号最大被当成标题。"""
    builder = PdfBuilder()
    page = builder.doc.new_page(width=600, height=800)
    page.insert_text((60, 40), "arXiv:2407.21033v3 [cs.IR] 25 Jan 2025", fontsize=20, fontname="helv")
    y = write_lines(page, 90, [("A Real Paper Title About Recognition", 14, "hebo")])
    write_lines(page, y, BODY_LINES)
    paper = parse_pdf(builder.save(tmp_path / "stamp.pdf"))
    assert paper.title == "A Real Paper Title About Recognition" and paper.title_source == "layout"


def test_abstract_with_period_opens_abstract_section(tmp_path):
    """回归：`Abstract.` 没被识别，摘要留在不可检索的首页部分。"""
    builder = PdfBuilder()
    page = builder.doc.new_page(width=600, height=800)
    write_lines(page, 90, [("Abstract. We study a task and it goes on for a long while.", 10, "helv"), *BODY_LINES])
    paper = parse_pdf(builder.save(tmp_path / "abstract.pdf"))
    section = paper.sections[-1]
    assert section.section_type == SectionType.ABSTRACT
    assert paper.paragraphs[-1].text.startswith("We study a task")


def aaai_paper(tmp_path):
    """AAAI 的版式：无编号标题和正文同块，字号区分层级，参考文献和附录也一样。"""
    builder = PdfBuilder()
    first = builder.doc.new_page(width=600, height=800)
    y = write_lines(first, 60, [("A Long Enough Paper Title For Parsing", 14, "hebo")])
    y = write_lines(first, y, [("Abstract", 11, "hebo")])
    y = write_lines(first, y, BODY_LINES)
    write_lines(first, y, [("Introduction", 12, "hebo"), *BODY_LINES])
    second = builder.doc.new_page(width=600, height=800)
    y = write_lines(second, 60, [("Our Method", 12, "hebo"), *BODY_LINES])
    y = write_lines(second, y, [("Fusion Net", 11, "hebo"), *BODY_LINES])
    write_lines(second, y, [("Conclusion", 12, "hebo"), *BODY_LINES])
    third = builder.doc.new_page(width=600, height=800)
    write_lines(third, 60, [("References", 12, "hebo"), ("Carion, N. 2020. A cited paper title goes here.", 10, "helv"), *BODY_LINES])
    return parse_pdf(builder.save(tmp_path / "aaai.pdf"))


def test_headings_inside_body_blocks_are_split(tmp_path):
    """回归：标题和正文同块时没被识别，全篇都归到 Abstract。"""
    paper = aaai_paper(tmp_path)
    found = {section.title: section for section in paper.sections}
    assert {"Abstract", "Introduction", "Our Method", "Fusion Net", "Conclusion", "References"} <= set(found)
    assert found["Introduction"].section_type == SectionType.INTRODUCTION
    assert found["Our Method"].section_type == SectionType.METHOD
    assert found["Conclusion"].section_type == SectionType.CONCLUSION
    assert found["References"].section_type == SectionType.REFERENCES
    assert not any(text.startswith(("Introduction", "References")) for text in texts(paper))


def test_font_size_sets_level_and_subsections_inherit_type(tmp_path):
    found = {section.title: section for section in aaai_paper(tmp_path).sections}
    assert found["Our Method"].level == 1 and found["Fusion Net"].level == 2
    assert found["Fusion Net"].section_type == SectionType.METHOD
    assert found["Conclusion"].level == 1


def test_author_name_in_large_bold_is_not_a_heading(tmp_path):
    builder = PdfBuilder()
    page = builder.doc.new_page(width=600, height=800)
    y = write_lines(page, 60, [("A Long Enough Paper Title For Parsing", 14, "hebo")])
    y = write_lines(page, y, [("Feng Chen", 12, "hebo")])
    y = write_lines(page, y, [("1 Introduction", 12, "hebo")])
    write_lines(page, y, BODY_LINES)
    titles = [section.title for section in parse_pdf(builder.save(tmp_path / "author.pdf")).sections]
    assert "Feng Chen" not in titles and "Introduction" in titles


def test_title_starting_with_a_is_not_appendix_a(tmp_path):
    """回归：`A Survey ...` 曾被当成附录 A，开出一个假章节。"""
    builder = PdfBuilder()
    page = builder.doc.new_page(width=600, height=800)
    y = write_lines(page, 60, [("A Survey of Named Entity Recognition", 14, "hebo")])
    y = write_lines(page, y, [("1 Introduction", 12, "hebo")])
    write_lines(page, y, BODY_LINES)
    paper = parse_pdf(builder.save(tmp_path / "survey.pdf"))
    assert not any(section.section_type == SectionType.APPENDIX for section in paper.sections)
    assert paper.title == "A Survey of Named Entity Recognition"


def test_lettered_appendix_keeps_its_clean_title(tmp_path):
    builder = PdfBuilder()
    page = builder.doc.new_page(width=600, height=800)
    y = write_lines(page, 60, [("1 Introduction", 12, "hebo"), *BODY_LINES])
    y = write_lines(page, y, [("2 Method", 12, "hebo"), *BODY_LINES])
    y = write_lines(page, y, [("References", 12, "hebo"), *BODY_LINES])
    y = write_lines(page, y, [("A Appendix", 12, "hebo")])
    write_lines(page, y, BODY_LINES)
    found = {section.title: section for section in parse_pdf(builder.save(tmp_path / "appendix.pdf")).sections}
    assert found["Appendix"].section_type == SectionType.APPENDIX
    assert "A Appendix" not in found


def test_one_off_large_bold_label_is_not_a_heading(tmp_path):
    builder = PdfBuilder()
    page = builder.doc.new_page(width=600, height=800)
    y = write_lines(page, 60, [("Introduction", 12, "hebo"), *BODY_LINES])
    y = write_lines(page, y, [("Method", 12, "hebo"), *BODY_LINES])
    y = write_lines(page, y, [("Ground Truth MQSPN TIGER", 11, "hebo")])
    write_lines(page, y, BODY_LINES)
    titles = [section.title for section in parse_pdf(builder.save(tmp_path / "label.pdf")).sections]
    assert "Ground Truth MQSPN TIGER" not in titles


@pytest.mark.parametrize("label", ["HR", "Analysis of quantity. To explore the impact of"])
def test_formula_fragments_and_run_in_titles_are_not_sections(tmp_path, label):
    builder = PdfBuilder()
    page = builder.doc.new_page(width=600, height=800)
    y = write_lines(page, 60, [("Introduction", 12, "hebo"), *BODY_LINES])
    y = write_lines(page, y, [("Method", 12, "hebo"), *BODY_LINES])
    y = write_lines(page, y, [(label, 10, "hebo")])
    write_lines(page, y, BODY_LINES)
    titles = [section.title for section in parse_pdf(builder.save(tmp_path / "runin.pdf")).sections]
    assert label not in titles


def test_numbered_bold_heading_may_end_with_period(tmp_path):
    builder = PdfBuilder()
    page = builder.doc.new_page(width=600, height=800)
    y = write_lines(page, 60, [("4 Experiments", 12, "hebo")])
    y = write_lines(page, y, BODY_LINES)
    y = write_lines(page, y, [("4.3 Ablation Study.", 10, "hebo")])
    write_lines(page, y, BODY_LINES)
    found = {section.title: section for section in parse_pdf(builder.save(tmp_path / "period.pdf")).sections}
    assert found["Ablation Study"].level == 2


def test_repeated_page_header_and_page_numbers_are_removed(tmp_path):
    builder = PdfBuilder()
    for number in range(5):
        page = builder.page([body_block()], header=f"Journal of Things {number + 1} (2025) 100")
        page.insert_text((300, 790), str(number + 1), fontsize=8, fontname="helv")
    paper = parse_pdf(builder.save(tmp_path / "e.pdf"))
    joined = " ".join(texts(paper))
    assert "Journal of Things" not in joined
    assert paper.stats.repeated_lines_removed >= 5


def test_paragraph_continues_across_pages(tmp_path):
    builder = PdfBuilder()
    builder.page([BODY[:80] + "\n" + BODY[:80] + "\nthis sentence is split across the"])
    builder.page(["page boundary and ends here.\n" + BODY[:80] + "\nThe paragraph ends here."])
    paper = parse_pdf(builder.save(tmp_path / "f.pdf"))
    merged = [text for text in texts(paper) if "split across the page boundary" in text]
    assert len(merged) == 1
    paragraph = next(p for p in paper.paragraphs if "split across" in p.text)
    assert (paragraph.page_start, paragraph.page_end) == (1, 2)


def test_table_caption_groups_small_content(tmp_path):
    builder = PdfBuilder()
    builder.page(
        [
            body_block(),
            ("Table 1: Scores of models", 8, "helv"),
            ("Model Pre Rec F1", 7, "helv"),
            ("A 80.11 70.22 75.33", 7, "helv"),
            body_block(),
        ]
    )
    paper = parse_pdf(builder.save(tmp_path / "g.pdf"))
    tables = [p for p in paper.paragraphs if p.kind == ChunkKind.TABLE]
    assert len(tables) == 1
    assert tables[0].text.startswith("Table 1: Scores of models")
    assert "80.11" in tables[0].text


def test_captions_below_tables_keep_each_table_separate(tmp_path):
    """ACL 的标题在表格下方，第二张表的内容不能归到第一个标题下。"""
    builder = PdfBuilder()
    builder.page(
        [
            body_block(),
            ("Alpha 11.11 22.22 33.33 44.44 55.55 66.66", 7, "helv"),
            ("Table 1: First scores", 8, "helv"),
            ("Beta 77.77 88.88 99.99 12.34 56.78 90.12", 7, "helv"),
            ("Table 2: Second scores", 8, "helv"),
            body_block(),
        ]
    )
    paper = parse_pdf(builder.save(tmp_path / "below.pdf"))
    tables = [p.text for p in paper.paragraphs if p.kind == ChunkKind.TABLE]
    assert len(tables) == 2
    assert tables[0].startswith("Table 1: First scores") and "Alpha" in tables[0] and "Beta" not in tables[0]
    assert tables[1].startswith("Table 2: Second scores") and "Beta" in tables[1]


def test_captions_above_tables_keep_each_table_separate(tmp_path):
    builder = PdfBuilder()
    builder.page(
        [
            body_block(),
            ("Table 1: First scores", 8, "helv"),
            ("Alpha 11.11 22.22 33.33 44.44 55.55 66.66", 7, "helv"),
            ("Table 2: Second scores", 8, "helv"),
            ("Beta 77.77 88.88 99.99 12.34 56.78 90.12", 7, "helv"),
            body_block(),
        ]
    )
    paper = parse_pdf(builder.save(tmp_path / "above.pdf"))
    tables = [p.text for p in paper.paragraphs if p.kind == ChunkKind.TABLE]
    assert len(tables) == 2
    assert "Alpha" in tables[0] and "Beta" not in tables[0]
    assert "Beta" in tables[1]


def test_footnote_is_not_merged_into_table(tmp_path):
    builder = PdfBuilder()
    builder.page(
        [
            body_block(),
            ("1Here, this metric refers to the accuracy of the detector.", 7, "helv"),
            ("Table 1: Scores", 8, "helv"),
            ("Alpha 11.11 22.22 33.33 44.44 55.55 66.66", 7, "helv"),
            body_block(),
        ]
    )
    paper = parse_pdf(builder.save(tmp_path / "foot.pdf"))
    tables = [p.text for p in paper.paragraphs if p.kind == ChunkKind.TABLE]
    notes = [p.text for p in paper.paragraphs if p.kind == ChunkKind.NOTE]
    assert len(tables) == 1 and "Here" not in tables[0]
    assert any("accuracy of the detector" in note for note in notes)


def test_short_numeric_fragments_are_not_tables(tmp_path):
    builder = PdfBuilder()
    builder.page([body_block(), ("i=1", 6, "helv"), body_block(), ("Fusion 127 (2026) 103800", 6, "helv"), body_block()])
    paper = parse_pdf(builder.save(tmp_path / "frag.pdf"))
    assert not [p for p in paper.paragraphs if p.kind == ChunkKind.TABLE]
    assert not any("i=1" in text or "103800" in text for text in texts(paper))


def test_body_sentence_starting_with_table_is_not_a_caption(tmp_path):
    builder = PdfBuilder()
    builder.page(["Table 3 shows the test results after training.\n" + body_block()])
    paper = parse_pdf(builder.save(tmp_path / "h.pdf"))
    assert all(p.kind == ChunkKind.TEXT for p in paper.paragraphs)


def test_figure_labels_are_dropped_but_caption_kept(tmp_path):
    builder = PdfBuilder()
    builder.page([body_block(), ("Box A", 5, "helv"), ("Fig. 1. Overview of the model.", 8, "helv"), body_block()])
    paper = parse_pdf(builder.save(tmp_path / "i.pdf"))
    assert not any("Box A" in text for text in texts(paper))
    captions = [p for p in paper.paragraphs if p.kind == ChunkKind.CAPTION]
    assert [c.text for c in captions] == ["Fig. 1. Overview of the model."]
    assert paper.stats.dropped_chars > 0


def test_references_are_kept_but_marked(tmp_path):
    builder = PdfBuilder()
    builder.page([("1 Introduction", 12, "hebo"), body_block(), ("References", 12, "hebo"), ("[1] A. Author. A title. 2020.", 7, "helv")])
    path = builder.save(tmp_path / "j.pdf")
    from deep_research_agent.ingest import chunk_paper

    chunks = chunk_paper(parse_pdf(path), "p")
    references = [chunk for chunk in chunks if chunk.section_type == SectionType.REFERENCES]
    assert references and not references[0].retrievable


def test_table_after_references_returns_to_body_section(tmp_path):
    """Elsevier 的 PDF 把同页浮动表格排在参考文献之后。"""
    builder = PdfBuilder()
    builder.page(
        [
            ("4 Experiments", 12, "hebo"),
            body_block(),
            ("References", 12, "hebo"),
            ("[1] A. Author. A title. 2020.", 7, "helv"),
            ("Table 9 Performance of models", 7, "helv"),
            ("Alpha 11.11 22.22 33.33 44.44 55.55 66.66", 6, "helv"),
            ("[2] B. Author. Another title. 2021.", 7, "helv"),
        ]
    )
    from deep_research_agent.ingest import chunk_paper

    chunks = chunk_paper(parse_pdf(builder.save(tmp_path / "float.pdf")), "p")
    table = next(chunk for chunk in chunks if chunk.kind == ChunkKind.TABLE)
    assert table.section_type == SectionType.EXPERIMENT
    assert table.retrievable
    assert "Alpha" in table.text and "[2]" not in table.text
    references = " ".join(chunk.text for chunk in chunks if chunk.section_type == SectionType.REFERENCES)
    assert "[1]" in references and "[2]" in references
    assert "Alpha" not in references


def test_reference_continuation_is_not_absorbed_into_float_table(tmp_path):
    """下一栏接续的参考文献不以 [n] 开头，也不能被算进表格。"""
    builder = PdfBuilder()
    page = builder.page([("4 Experiments", 12, "hebo"), body_block(), ("References", 12, "hebo"), ("[1] A. Author. A title about", 7, "helv")])
    page.insert_text((320, 80), "Table 9 Performance of models", fontsize=7, fontname="helv")
    page.insert_text((320, 92), "Alpha 11.11 22.22 33.33 44.44 55.55 66.66", fontsize=6, fontname="helv")
    page.insert_text((320, 300), "the end of a reference entry, 2020.", fontsize=7, fontname="helv")

    from deep_research_agent.ingest import chunk_paper

    chunks = chunk_paper(parse_pdf(builder.save(tmp_path / "cont.pdf")), "p")
    tables = [chunk for chunk in chunks if chunk.kind == ChunkKind.TABLE]
    assert len(tables) == 1
    assert "Alpha" in tables[0].text
    assert "reference entry" not in tables[0].text
    references = " ".join(chunk.text for chunk in chunks if chunk.section_type == SectionType.REFERENCES)
    assert "reference entry" in references


def test_doc_id_is_based_on_content(tmp_path):
    builder = PdfBuilder()
    builder.page([body_block()])
    first = builder.save(tmp_path / "one.pdf")
    second = tmp_path / "renamed.pdf"
    second.write_bytes(first.read_bytes())
    assert parse_pdf(first).doc_id == parse_pdf(second).doc_id


def test_pdf_without_text_layer_raises(tmp_path):
    builder = PdfBuilder()
    builder.doc.new_page()
    path = builder.save(tmp_path / "empty.pdf")
    with pytest.raises(PdfParseError, match="文本层"):
        parse_pdf(path)


def test_directory_reports_failures_and_keeps_good_papers(tmp_path):
    builder = PdfBuilder()
    builder.page([body_block(), body_block(), body_block()])
    builder.save(tmp_path / "good.pdf")
    (tmp_path / "bad.pdf").write_bytes(b"this is not a pdf")
    result = ingest_directory(tmp_path)
    assert [paper.paper_id for paper in result.papers] == ["paper_001"]
    assert list(result.failures) == ["bad.pdf"]


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_directory(tmp_path / "missing")


@pytest.mark.parametrize(
    "title, expected",
    [
        ("References", SectionType.REFERENCES),
        ("Acknowledgments", SectionType.BACK_MATTER),
        ("Experiments and results", SectionType.EXPERIMENT),
        ("The proposed model", SectionType.METHOD),
        ("Conclusion and future work", SectionType.CONCLUSION),
        ("Something else", SectionType.OTHER),
    ],
)
def test_classify_section(title, expected):
    assert classify_section(title) == expected
