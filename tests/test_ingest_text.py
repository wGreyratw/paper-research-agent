import pytest

from deep_research_agent.ingest.text import (
    build_vocabulary,
    digit_ratio,
    ends_sentence,
    join_lines,
    normalize_heading,
    normalize_line,
    split_sentences,
)


@pytest.mark.parametrize(
    "lines, expected",
    [
        (["possibly incorpo-", "rating intermediate"], "possibly incorporating intermediate"),
        (["soft exten­", "sion"], "soft extension"),
        (["publicly available Twitter-", "GMNER dataset"], "publicly available Twitter-GMNER dataset"),
        (["two", "lines"], "two lines"),
        (["", "  only  ", ""], "only"),
    ],
)
def test_join_lines(lines, expected):
    assert join_lines(lines) == expected


def test_join_lines_keeps_hyphen_when_document_uses_compound():
    vocabulary = build_vocabulary(["cross-modal alignment appears here"])
    assert join_lines(["the cross-", "modal module"], vocabulary) == "the cross-modal module"


def test_join_lines_prefers_plain_word_when_both_forms_exist():
    vocabulary = build_vocabulary(["multi-modal input", "multimodal input"])
    assert join_lines(["multi-", "modal"], vocabulary) == "multimodal"


def test_normalize_line_expands_ligatures_and_math_letters():
    assert normalize_line("eﬃcient  \U0001d446") == "efficient S"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("First one. Second one.", ["First one.", "Second one."]),
        ("Li et al. [3] did it. Next one.", ["Li et al. [3] did it.", "Next one."]),
        ("See Fig. 3 for this. Also Eq. 2 is used.", ["See Fig. 3 for this.", "Also Eq. 2 is used."]),
        ("Methods, e.g. BERT, work. Done!", ["Methods, e.g. BERT, work.", "Done!"]),
        ("The F1 is 84.61 here. Next.", ["The F1 is 84.61 here.", "Next."]),
        ("Is it? Yes it is.", ["Is it?", "Yes it is."]),
        ("No terminal punctuation", ["No terminal punctuation"]),
    ],
)
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


@pytest.mark.parametrize(
    "heading",
    ["2.1. Visual grounding", "2.1 Visual Grounding", "A. Visual Grounding", "IV. VISUAL GROUNDING", "1) Visual Grounding"],
)
def test_normalize_heading_ignores_numbering_and_case(heading):
    assert normalize_heading(heading) == "visualgrounding"


def test_ends_sentence():
    assert ends_sentence('done."')
    assert ends_sentence("as follows:")
    assert not ends_sentence("possibly incorporating")


def test_digit_ratio():
    assert digit_ratio("12 34") == 1.0
    assert digit_ratio("ab") == 0.0
    assert digit_ratio("") == 0.0
