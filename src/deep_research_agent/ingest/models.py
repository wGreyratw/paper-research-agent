"""解析和切分的数据结构。"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ChunkKind(str, Enum):
    TEXT = "text"
    TABLE = "table"
    CAPTION = "caption"
    NOTE = "note"


class SectionType(str, Enum):
    FRONT = "front"
    ABSTRACT = "abstract"
    INTRODUCTION = "introduction"
    RELATED_WORK = "related_work"
    METHOD = "method"
    EXPERIMENT = "experiment"
    DISCUSSION = "discussion"
    CONCLUSION = "conclusion"
    BACK_MATTER = "back_matter"
    REFERENCES = "references"
    APPENDIX = "appendix"
    OTHER = "other"


NON_RETRIEVABLE_SECTIONS = {SectionType.FRONT, SectionType.REFERENCES, SectionType.BACK_MATTER}


class Section(BaseModel):
    title: str
    level: int
    path: list[str]
    section_type: SectionType
    page: int


class Paragraph(BaseModel):
    """一段连续内容，可以跨栏或跨页。"""

    text: str
    kind: ChunkKind = ChunkKind.TEXT
    page_start: int
    page_end: int
    section_index: int


class IngestStats(BaseModel):
    toc_entries: int = 0
    toc_matched: int = 0
    toc_unmatched: list[str] = Field(default_factory=list)
    heading_source: str = "none"
    body_font_size: float = 0.0
    repeated_lines_removed: int = 0
    dropped_chars: int = 0
    merged_paragraphs: int = 0


class ParsedPaper(BaseModel):
    doc_id: str
    title: str
    title_source: str
    file_path: str
    page_count: int
    sections: list[Section]
    paragraphs: list[Paragraph]
    stats: IngestStats


class Chunk(BaseModel):
    chunk_id: str
    paper_id: str
    doc_id: str
    order: int
    kind: ChunkKind
    text: str
    section_title: str
    section_path: list[str]
    section_type: SectionType
    page_start: int
    page_end: int
    retrievable: bool
    prev_chunk_id: str | None = None
    next_chunk_id: str | None = None
    hard_split: bool = False
    """单句过长、只能按词边界切开时为 True，方便抽查。"""
