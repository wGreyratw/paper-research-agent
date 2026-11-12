from deep_research_agent.ingest import ChunkingConfig, ChunkKind, IngestStats, ParsedPaper, Section, chunk_paper
from deep_research_agent.ingest.models import Paragraph, SectionType


def make_paper(paragraphs, section_type=SectionType.METHOD):
    sections = [
        Section(title="Method", level=1, path=["Method"], section_type=section_type, page=1),
        Section(title="Results", level=1, path=["Results"], section_type=SectionType.EXPERIMENT, page=2),
    ]
    return ParsedPaper(
        doc_id="abc",
        title="T",
        title_source="metadata",
        file_path="x.pdf",
        page_count=2,
        sections=sections,
        paragraphs=paragraphs,
        stats=IngestStats(),
    )


def para(text, section=0, kind=ChunkKind.TEXT, page=1):
    return Paragraph(text=text, kind=kind, page_start=page, page_end=page, section_index=section)


def sentence(index, length=100):
    body = f"Sentence number {index} "
    return (body + "x" * max(0, length - len(body) - 1)) + "."


def test_short_paragraph_is_one_chunk_with_metadata():
    chunks = chunk_paper(make_paper([para("A short paragraph that ends here.")]), "paper_001")
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "paper_001_c0001"
    assert chunk.section_path == ["Method"]
    assert chunk.section_type == SectionType.METHOD
    assert chunk.retrievable is True


def test_long_paragraph_splits_only_at_sentence_boundaries():
    sentences = [sentence(index) for index in range(25)]
    config = ChunkingConfig(max_chars=500, min_chars=50)
    chunks = chunk_paper(make_paper([para(" ".join(sentences))]), "p", config)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 500 for chunk in chunks)
    assert all(chunk.text.endswith(".") for chunk in chunks)
    assert " ".join(chunk.text for chunk in chunks) == " ".join(sentences)
    assert not any(chunk.hard_split for chunk in chunks)


def test_overlong_sentence_splits_on_word_boundary_and_is_flagged():
    words = " ".join(["word"] * 300)
    chunks = chunk_paper(make_paper([para(words)]), "p", ChunkingConfig(max_chars=200, min_chars=10))
    assert all(chunk.hard_split for chunk in chunks)
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    assert all(set(chunk.text.split()) == {"word"} for chunk in chunks)


def test_short_neighbors_merge_within_section_only():
    paragraphs = [para("Short one.", 0), para("Short two.", 0), para("Other section.", 1, page=2)]
    chunks = chunk_paper(make_paper(paragraphs), "p")
    assert [chunk.text for chunk in chunks] == ["Short one. Short two.", "Other section."]
    assert chunks[1].section_title == "Results"


def test_long_paragraphs_are_not_merged():
    first, second = "a" * 600 + ".", "b" * 600 + "."
    chunks = chunk_paper(make_paper([para(first), para(second)]), "p")
    assert len(chunks) == 2


def test_table_is_not_merged_with_text_and_stays_whole():
    table = "Table 1: Scores\nModel F1\nA 80.1"
    paragraphs = [para("Short text."), para(table, kind=ChunkKind.TABLE), para("More text.")]
    chunks = chunk_paper(make_paper(paragraphs), "p")
    assert [chunk.kind for chunk in chunks] == [ChunkKind.TEXT, ChunkKind.TABLE, ChunkKind.TEXT]
    assert chunks[1].text == table


def test_large_table_splits_by_row_and_repeats_caption():
    rows = "\n".join(f"Row{index} 1.0 2.0" for index in range(100))
    table = f"Table 2: Big\n{rows}"
    chunks = chunk_paper(make_paper([para(table, kind=ChunkKind.TABLE)]), "p", ChunkingConfig(max_table_chars=300))
    assert len(chunks) > 1
    assert all(chunk.text.startswith("Table 2: Big") for chunk in chunks)
    assert all(len(chunk.text) <= 300 for chunk in chunks)


def test_neighbors_are_linked_in_order():
    paragraphs = [para("a" * 600 + "."), para("b" * 600 + "."), para("c" * 600 + ".")]
    chunks = chunk_paper(make_paper(paragraphs), "p")
    assert chunks[0].prev_chunk_id is None
    assert chunks[0].next_chunk_id == chunks[1].chunk_id
    assert chunks[1].prev_chunk_id == chunks[0].chunk_id
    assert chunks[2].next_chunk_id is None


def test_references_and_front_matter_are_not_retrievable():
    for section_type in (SectionType.REFERENCES, SectionType.FRONT, SectionType.BACK_MATTER):
        chunks = chunk_paper(make_paper([para("Some text.")], section_type), "p")
        assert chunks[0].retrievable is False
