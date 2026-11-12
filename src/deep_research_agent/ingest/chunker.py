"""把段落切成 chunk：不跨章节，不在单词或句子中间切断。"""

from __future__ import annotations

from dataclasses import dataclass

from .models import NON_RETRIEVABLE_SECTIONS, Chunk, ChunkKind, Paragraph, ParsedPaper, Section
from .text import split_sentences


@dataclass(frozen=True)
class ChunkingConfig:
    max_chars: int = 1000
    min_chars: int = 200
    max_table_chars: int = 2400


@dataclass
class _Piece:
    text: str
    kind: ChunkKind
    section_index: int
    page_start: int
    page_end: int
    hard_split: bool = False


def chunk_paper(paper: ParsedPaper, paper_id: str, config: ChunkingConfig | None = None) -> list[Chunk]:
    config = config or ChunkingConfig()
    pieces: list[_Piece] = []
    for paragraph in paper.paragraphs:
        if paragraph.kind == ChunkKind.TABLE:
            pieces.extend(_split_table(paragraph, config))
        else:
            pieces.extend(_split_paragraph(paragraph, config))

    merged = _merge_short_text(pieces, config)
    chunks = [
        _to_chunk(piece, order, paper, paper_id, paper.sections[piece.section_index])
        for order, piece in enumerate(merged, start=1)
    ]
    for previous, current in zip(chunks, chunks[1:]):
        previous.next_chunk_id = current.chunk_id
        current.prev_chunk_id = previous.chunk_id
    return chunks


def _to_chunk(piece: _Piece, order: int, paper: ParsedPaper, paper_id: str, section: Section) -> Chunk:
    return Chunk(
        chunk_id=f"{paper_id}_c{order:04d}",
        paper_id=paper_id,
        doc_id=paper.doc_id,
        order=order,
        kind=piece.kind,
        text=piece.text,
        section_title=section.title,
        section_path=section.path,
        section_type=section.section_type,
        page_start=piece.page_start,
        page_end=piece.page_end,
        retrievable=section.section_type not in NON_RETRIEVABLE_SECTIONS,
        hard_split=piece.hard_split,
    )


def _split_paragraph(paragraph: Paragraph, config: ChunkingConfig) -> list[_Piece]:
    def make(text: str, hard_split: bool = False) -> _Piece:
        return _Piece(text, paragraph.kind, paragraph.section_index, paragraph.page_start, paragraph.page_end, hard_split)

    if len(paragraph.text) <= config.max_chars:
        return [make(paragraph.text)]

    pieces: list[_Piece] = []
    buffer = ""
    for sentence in split_sentences(paragraph.text):
        if len(sentence) > config.max_chars:
            if buffer:
                pieces.append(make(buffer))
                buffer = ""
            pieces.extend(make(part, True) for part in _split_long_sentence(sentence, config.max_chars))
        elif not buffer:
            buffer = sentence
        elif len(buffer) + 1 + len(sentence) <= config.max_chars:
            buffer = f"{buffer} {sentence}"
        else:
            pieces.append(make(buffer))
            buffer = sentence
    if buffer:
        pieces.append(make(buffer))
    return pieces


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """极少数单句超长时才用：按词边界切开，并标记 hard_split。"""
    parts: list[str] = []
    remaining = sentence
    while len(remaining) > max_chars:
        cut = remaining.rfind(" ", 0, max_chars)
        if cut <= 0:
            cut = max_chars
        parts.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def _split_table(paragraph: Paragraph, config: ChunkingConfig) -> list[_Piece]:
    """表格尽量完整。过大时按行切开，每块都带上标题行。"""
    def make(text: str) -> _Piece:
        return _Piece(text, ChunkKind.TABLE, paragraph.section_index, paragraph.page_start, paragraph.page_end)

    if len(paragraph.text) <= config.max_table_chars:
        return [make(paragraph.text)]

    lines = paragraph.text.split("\n")
    caption = lines[0][: config.max_table_chars // 4]
    pieces: list[_Piece] = []
    buffer = lines[0]
    for line in lines[1:]:
        if len(buffer) + 1 + len(line) > config.max_table_chars:
            pieces.append(make(buffer))
            buffer = f"{caption}\n{line}"
        else:
            buffer = f"{buffer}\n{line}"
    pieces.append(make(buffer))

    expanded: list[_Piece] = []
    for piece in pieces:
        if len(piece.text) <= config.max_table_chars:
            expanded.append(piece)
        else:
            # 单行过长的表格（列被抽成一行）只能按词边界切开
            expanded.extend(
                _Piece(part, ChunkKind.TABLE, piece.section_index, piece.page_start, piece.page_end, True)
                for part in _split_long_sentence(piece.text, config.max_table_chars)
            )
    return expanded


def _merge_short_text(pieces: list[_Piece], config: ChunkingConfig) -> list[_Piece]:
    """同一节内把相邻的短正文合并，长度不超过上限。表格和图注不参与。"""
    merged: list[_Piece] = []
    for piece in pieces:
        previous = merged[-1] if merged else None
        can_merge = (
            previous is not None
            and piece.kind == ChunkKind.TEXT
            and previous.kind == ChunkKind.TEXT
            and previous.section_index == piece.section_index
            and not previous.hard_split
            and not piece.hard_split
            and (len(previous.text) < config.min_chars or len(piece.text) < config.min_chars)
            and len(previous.text) + 1 + len(piece.text) <= config.max_chars
        )
        if can_merge:
            previous.text = f"{previous.text} {piece.text}"
            previous.page_end = max(previous.page_end, piece.page_end)
        else:
            merged.append(piece)
    return merged
