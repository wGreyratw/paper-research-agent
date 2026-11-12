"""把 PDF 解析成带章节的段落。

几条来自真实论文的决定：
- 不用 page.find_tables()：它在开发集上漏检或把表格切碎，甚至把图中文字当成表。
  这里用“表格标题 + 相邻的小字号内容块”识别表格。
- 阅读顺序直接用 PyMuPDF 的块顺序。按栏重排反而会打乱 Elsevier 首页的摘要。
- 标题优先用 PDF 目录，字号不可靠（期刊名的字号可能比论文标题还大）。
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from .models import ChunkKind, IngestStats, Paragraph, ParsedPaper, Section, SectionType
from .text import (
    SOFT_HYPHEN,
    build_vocabulary,
    collapse_spaces,
    digit_ratio,
    ends_sentence,
    join_lines,
    normalize_heading,
    normalize_line,
    strip_heading_number,
)

BODY_SIZE_RATIO = 0.92
HEADING_SIZE_RATIO = 0.95
LARGER_THAN_BODY_RATIO = 1.03
MIN_TIER_LINES = 2
MIN_HEADING_CHARS = 4
EDGE_MARGIN = 0.08
REPEATED_PAGE_RATIO = 0.3
MAX_HEADING_LINES = 3
MAX_HEADING_CHARS = 140
MIN_UNCAPTIONED_TABLE_CHARS = 40
MAX_TABLE_ROW_OVERLAP = 2.0
MAX_TABLE_ROW_GAP = 30.0

# 不能开忽略大小写：要靠后面的大写字母区分“Table 2 Brief ...”（标题）和“Table 3 shows ...”（正文）
_TABLE_CAPTION = re.compile(r"^(?:Table|TABLE)\s+(?:\d+|[IVXL]+)(?:\s*[:.]|\s*$|\s+[A-Z])")
_FIGURE_CAPTION = re.compile(r"^(?:fig\.?|figure)\s*\d+\s*[:.]", re.IGNORECASE)
_FOOTNOTE = re.compile(r"^\d{1,2}\s*(?:[A-Z][a-z]|https?:)")
_REFERENCE_ENTRY = re.compile(r"^\[\d+\]")
_ABSTRACT_RUN_IN = re.compile(r"^abstract\s*[—:–.-]\s*", re.IGNORECASE)
_RUN_IN_SENTENCE = re.compile(r"[.:]\s+[A-Z]")
_ABSTRACT_HEADING = re.compile(r"^(?:abstract|a\s*b\s*s\s*t\s*r\s*a\s*c\s*t)$", re.IGNORECASE)
_BACK_MATTER_HEADING = re.compile(
    r"^(?:references|bibliography|acknowledge?ments?|ethics statement|data availability|"
    r"declaration of competing interest|credit authorship contribution statement)$",
    re.IGNORECASE,
)
_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+[A-Z]")
_LETTERED_HEADING = re.compile(r"^([A-Z])(\.\d+)*\.?\s+[A-Z]")
_APPENDIX_HEADING = re.compile(r"^appendix\b", re.IGNORECASE)
_LETTERED_APPENDIX = re.compile(r"^[A-Z]\.?\s+appendix\b", re.IGNORECASE)
_RUN_IN_HEADING = re.compile(r"^\s*(?:\d+\)|[a-z]\))\s*([^:]{3,160}):\s*(.*)$")
_PUBLISHER_LINE = re.compile(
    r"(?:©|\bdoi\.org\b|^received\b|^available online\b|^corresponding author|^e-?mail\b|"
    r"^\*\s*corresponding|\bpublished by elsevier\b|^contents lists available|^journal homepage)",
    re.IGNORECASE,
)
_NOT_TITLE = re.compile(
    r"^(?:arxiv:\d|findings of the|proceedings of|contents lists available|journal homepage|this article has been)",
    re.IGNORECASE,
)

_TEXT_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_LIGATURES


class PdfParseError(RuntimeError):
    """PDF 无法打开，或没有可用的文本层。"""


@dataclass
class Line:
    text: str
    size: float
    bold: bool
    y0: float
    y1: float
    x0: float
    max_size: float = 0.0
    """行内最大字号。小型大写标题（如 IEEE 的 V. EXPERIMENTS）的主要字号偏小，要看这个值。"""


@dataclass
class Block:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    lines: list[Line]

    @property
    def raw_text(self) -> str:
        return " ".join(line.text for line in self.lines)

    @property
    def char_count(self) -> int:
        return sum(len(line.text) for line in self.lines)

    @property
    def size(self) -> float:
        counts: Counter[float] = Counter()
        for line in self.lines:
            counts[round(line.size, 1)] += len(line.text)
        return counts.most_common(1)[0][0] if counts else 0.0

    @property
    def bold(self) -> bool:
        return bool(self.lines) and all(line.bold for line in self.lines)


def parse_pdf(path: str | Path) -> ParsedPaper:
    path = Path(path)
    data = path.read_bytes()
    doc_id = hashlib.sha256(data).hexdigest()[:16]
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as error:
        raise PdfParseError(f"无法打开 PDF：{path.name}（{error}）") from error

    with document:
        if document.needs_pass:
            raise PdfParseError(f"PDF 需要密码：{path.name}")
        pages = [_extract_blocks(page, number + 1) for number, page in enumerate(document)]
        if sum(block.char_count for blocks in pages for block in blocks) < 200:
            raise PdfParseError(f"PDF 没有可用的文本层：{path.name}")
        builder = _DocumentBuilder(path, doc_id, document.page_count, pages, document.get_toc(), document.metadata or {})
        return builder.build()


def _extract_blocks(page: pymupdf.Page, number: int) -> list[Block]:
    blocks: list[Block] = []
    for raw in page.get_text("dict", flags=_TEXT_FLAGS)["blocks"]:
        if raw.get("type") != 0:
            continue
        lines = _merge_same_baseline([_to_line(line) for line in raw["lines"]])
        lines = [line for line in lines if line.text]
        if lines:
            x0, y0, x1, y1 = raw["bbox"]
            blocks.append(Block(number, x0, y0, x1, y1, lines))
    return blocks


def _to_line(raw: dict) -> Line:
    text = normalize_line("".join(span["text"] for span in raw["spans"]))
    spans = [span for span in raw["spans"] if span["text"].strip()] or raw["spans"]
    dominant = max(spans, key=lambda span: len(span["text"]))
    font = dominant["font"].lower()
    bold = bool(dominant["flags"] & 16) or "bold" in font or "medi" in font
    x0, y0, _, y1 = raw["bbox"]
    return Line(text, dominant["size"], bold, y0, y1, x0, max(span["size"] for span in spans))


def _merge_same_baseline(lines: list[Line]) -> list[Line]:
    """把同一基线上被拆开的内容合并，例如标题的 `2.1` 和正文标题文字。"""
    merged: list[Line] = []
    for line in lines:
        previous = merged[-1] if merged else None
        if previous is not None and _same_baseline(previous, line) and line.x0 > previous.x0:
            previous.text = normalize_line(f"{previous.text} {line.text}")
            previous.size = max(previous.size, line.size)
            previous.max_size = max(previous.max_size, line.max_size)
            previous.bold = previous.bold and line.bold
            previous.y1 = max(previous.y1, line.y1)
        else:
            merged.append(line)
    return merged


def _same_baseline(left: Line, right: Line) -> bool:
    overlap = min(left.y1, right.y1) - max(left.y0, right.y0)
    return overlap > 0.6 * min(left.y1 - left.y0, right.y1 - right.y0)


class _DocumentBuilder:
    def __init__(self, path, doc_id, page_count, pages, toc, metadata) -> None:
        self.path = path
        self.doc_id = doc_id
        self.page_count = page_count
        self.pages = pages
        self.toc = toc
        self.metadata = metadata
        self.stats = IngestStats()
        self.sections: list[Section] = []
        self.paragraphs: list[Paragraph] = []
        self.pending_small: list[Block] = []
        self.last_text_index: int | None = None
        self.heading_remainder: str | None = None
        self.in_reference_float = False
        self.last_text_soft_hyphen = False

    def build(self) -> ParsedPaper:
        self._remove_repeated_lines()
        all_lines = [line.text for blocks in self.pages for block in blocks for line in block.lines]
        self.vocabulary = build_vocabulary(all_lines)
        self.body_size = self._detect_body_size()
        self.stats.body_font_size = self.body_size

        title, title_source = self._infer_title()
        self.toc_targets = self._prepare_toc(title)
        self.stats.toc_entries = len(self.toc_targets)
        self.stats.heading_source = "toc" if self.toc_targets else "layout"
        self.heading_tiers = self._detect_heading_tiers()

        self._open_section("Front matter", 1, SectionType.FRONT, 1)
        for blocks in self.pages:
            for block in blocks:
                self._process_block(block)
        self._flush_small()

        self.stats.toc_unmatched = [target.title for target in self.toc_targets if not target.matched]
        self.stats.toc_matched = len(self.toc_targets) - len(self.stats.toc_unmatched)
        return ParsedPaper(
            doc_id=self.doc_id,
            title=title,
            title_source=title_source,
            file_path=str(self.path),
            page_count=self.page_count,
            sections=self.sections,
            paragraphs=self.paragraphs,
            stats=self.stats,
        )

    # ---------- 预处理

    def _remove_repeated_lines(self) -> None:
        """去掉页眉页脚和出版社水印：在页面边缘反复出现的行。"""
        threshold = max(3, int(self.page_count * REPEATED_PAGE_RATIO))
        edge_counts: Counter[str] = Counter()
        heights = {block.page: 0.0 for blocks in self.pages for block in blocks}
        for blocks in self.pages:
            for block in blocks:
                heights[block.page] = max(heights[block.page], block.y1)
        for blocks in self.pages:
            seen: set[str] = set()
            for block in blocks:
                for line in block.lines:
                    if self._is_edge(line, heights[block.page]):
                        seen.add(self._repeat_key(line.text))
            edge_counts.update(seen)
        repeated = {key for key, count in edge_counts.items() if count >= threshold}

        for page_index, blocks in enumerate(self.pages):
            kept_blocks = []
            for block in blocks:
                kept = []
                for line in block.lines:
                    is_edge = self._is_edge(line, heights[block.page])
                    key = self._repeat_key(line.text)
                    is_page_number = is_edge and bool(re.fullmatch(r"\d{1,4}", line.text))
                    is_caption = bool(_TABLE_CAPTION.match(line.text) or _FIGURE_CAPTION.match(line.text))
                    if ((is_edge and key in repeated and not is_caption) or is_page_number):
                        self.stats.repeated_lines_removed += 1
                    else:
                        kept.append(line)
                if kept:
                    block.lines = kept
                    kept_blocks.append(block)
            self.pages[page_index] = kept_blocks

    @staticmethod
    def _is_edge(line: Line, page_bottom: float) -> bool:
        return line.y0 < page_bottom * EDGE_MARGIN or line.y1 > page_bottom * (1 - EDGE_MARGIN)

    @staticmethod
    def _repeat_key(text: str) -> str:
        return re.sub(r"\d+", "#", text)[:80].casefold()

    def _detect_body_size(self) -> float:
        counts: Counter[float] = Counter()
        for blocks in self.pages:
            for block in blocks:
                if len(block.lines) >= 3:
                    counts[block.size] += block.char_count
        if not counts:
            for blocks in self.pages:
                for block in blocks:
                    counts[block.size] += block.char_count
        return counts.most_common(1)[0][0]

    def _detect_heading_tiers(self) -> dict[float, int]:
        """没有目录时，用比正文大的粗体字号判断标题层级：字号越大层级越高。

        只出现一次的字号不算，例如图中的大号文字；首页的论文标题也不算。
        """
        first_page_bold = [
            line.size
            for block in self.pages[0]
            for line in block.lines
            if line.bold and not _NOT_TITLE.match(line.text)
        ] if self.pages else []
        title_size = max(first_page_bold, default=float("inf"))
        counts: Counter[float] = Counter()
        for blocks in self.pages:
            for block in blocks:
                for line in block.lines:
                    if self._looks_like_heading_line(line) and not (block.page == 1 and line.size >= title_size):
                        counts[round(line.size, 1)] += 1
        sizes = sorted((size for size, count in counts.items() if count >= MIN_TIER_LINES), reverse=True)
        return {size: level for level, size in enumerate(sizes, start=1)}

    def _looks_like_heading_line(self, line: Line) -> bool:
        text = collapse_spaces(line.text)
        return (
            line.bold
            and line.size > self.body_size * LARGER_THAN_BODY_RATIO
            and MIN_HEADING_CHARS <= len(text) <= MAX_HEADING_CHARS
            and not ends_sentence(text)
            and digit_ratio(text) <= 0.2
            and not _TABLE_CAPTION.match(text)
            and not _FIGURE_CAPTION.match(text)
        )

    def _infer_title(self) -> tuple[str, str]:
        meta = normalize_line(self.metadata.get("title") or "")
        if len(meta.split()) >= 4 and not _NOT_TITLE.match(meta):
            return meta, "metadata"
        if self.toc and self.toc[0][0] == 1 and len(self.toc[0][1].split()) >= 4 and len(self.toc) > 1 and self.toc[1][0] > 1:
            return normalize_line(self.toc[0][1]), "toc"
        first_page = self.pages[0] if self.pages else []
        candidates = [
            block
            for block in first_page
            if len(block.raw_text.split()) >= 4 and not _NOT_TITLE.match(block.raw_text) and "@" not in block.raw_text
        ]
        if candidates:
            best = max(candidates, key=lambda block: block.size)
            if best.size > self.body_size:
                # 换行的标题可能被拆成相邻的多个块
                parts = [best.raw_text]
                for block in first_page[first_page.index(best) + 1 :]:
                    if abs(block.size - best.size) > 0.1:
                        break
                    parts.append(block.raw_text)
                return collapse_spaces(" ".join(parts)), "layout"
        return self.path.stem, "filename"

    def _prepare_toc(self, title: str) -> list["_TocTarget"]:
        entries = list(self.toc)
        if entries and normalize_heading(entries[0][1]) == normalize_heading(title) and len(entries) > 1:
            entries = entries[1:]
        if not entries:
            return []
        base = min(level for level, _, _ in entries)
        return [
            _TocTarget(normalize_line(strip_heading_number(raw_title)), normalize_heading(raw_title), level - base + 1, page)
            for level, raw_title, page in entries
        ]

    # ---------- 主流程

    def _process_block(self, block: Block) -> None:
        """标题可能和正文在同一个块里，所以先逐行拆开。"""
        remainder, self.heading_remainder = self.heading_remainder, None
        if remainder and normalize_heading(block.raw_text) == remainder:
            return  # 折行标题的后半部分，已在上一个块计入

        for part in self._split_at_headings(block):
            if isinstance(part, Block):
                self._process_content(part)
            else:
                title, level, section_type = part
                self._flush_small()
                self._open_section(title, level, section_type, block.page)

    def _split_at_headings(self, block: Block) -> list:
        parts: list = []
        current: list[Line] = []

        def flush() -> None:
            nonlocal current
            if current:
                parts.append(Block(block.page, block.x0, block.y0, block.x1, block.y1, current))
                current = []

        index = 0
        while index < len(block.lines):
            match = self._match_heading_at(block, index)
            if match is None:
                current.append(block.lines[index])
                index += 1
                continue
            heading, consumed, remainder = match
            flush()
            parts.append(heading)
            if remainder:
                source = block.lines[index]
                current.append(Line(remainder, source.size, False, source.y0, source.y1, source.x0))
            index += consumed
        flush()

        if len(parts) == 1 and isinstance(parts[0], Block) and not self.toc_targets:
            heading = self._match_layout_heading(parts[0], collapse_spaces(parts[0].raw_text))
            if heading:
                return [heading]
        return parts

    def _match_heading_at(self, block: Block, index: int):
        """返回 ((标题, 层级, 类型), 消耗的行数, 同一行的剩余正文)，不是标题时返回 None。"""
        line = block.lines[index]
        text = collapse_spaces(line.text)

        if _ABSTRACT_HEADING.match(text):
            return ("Abstract", 1, SectionType.ABSTRACT), 1, None

        # 图中文字标签可能和目录标题相同，要求标题至少接近正文字号
        if line.max_size < self.body_size * BODY_SIZE_RATIO:
            return None

        if not self.toc_targets:
            return self._match_tier_heading(block, index)

        for consumed in range(min(MAX_HEADING_LINES, len(block.lines) - index), 0, -1):
            joined = " ".join(item.text for item in block.lines[index : index + consumed])
            if len(joined) > MAX_HEADING_CHARS:
                continue
            target = self._find_toc_target(normalize_heading(joined), block.page)
            if target:
                target.matched = True
                return (target.title, target.level, classify_section(target.title)), consumed, None

        # 标题折行后，后半部分可能落在下一个块里
        normalized_line = normalize_heading(text)
        if len(block.lines) == 1 and len(normalized_line) >= 12:
            for target in self.toc_targets:
                if (
                    not target.matched
                    and abs(target.page - block.page) <= 1
                    and target.normalized.startswith(normalized_line)
                ):
                    target.matched = True
                    self.heading_remainder = target.normalized[len(normalized_line) :]
                    return (target.title, target.level, classify_section(target.title)), 1, None

        # IEEE 的内嵌标题可能折行，如 `5) 很长的标题 + 换行 + 标题后半: 正文`
        for consumed in range(1, min(MAX_HEADING_LINES, len(block.lines) - index) + 1):
            joined = collapse_spaces(" ".join(item.text for item in block.lines[index : index + consumed]))
            run_in = _RUN_IN_HEADING.match(joined)
            if run_in:
                target = self._find_toc_target(normalize_heading(run_in.group(1)), block.page)
                if target:
                    target.matched = True
                    return (target.title, target.level, classify_section(target.title)), consumed, run_in.group(2)
                break

        bare = strip_heading_number(text)
        if _BACK_MATTER_HEADING.match(bare) and (line.bold or len(block.lines) == 1):
            title = bare.title()
            return (title, 1, classify_section(title)), 1, None
        return None

    def _match_tier_heading(self, block: Block, index: int):
        """没有目录时找块内的标题。部分论文（如 AAAI）的标题和正文在同一个块里。"""
        line = block.lines[index]
        size = round(line.size, 1)
        if size not in self.heading_tiers or not self._looks_like_heading_line(line):
            return None
        consumed = 1
        while (
            consumed < MAX_HEADING_LINES
            and index + consumed < len(block.lines)
            and round(block.lines[index + consumed].size, 1) == size
            and self._looks_like_heading_line(block.lines[index + consumed])
        ):
            consumed += 1
        text = collapse_spaces(" ".join(item.text for item in block.lines[index : index + consumed]))
        if len(text) > MAX_HEADING_CHARS:
            return None
        if _LETTERED_APPENDIX.match(text):
            return None  # `A Appendix` 交给字母编号的规则处理
        title = strip_heading_number(text)
        numbered = _NUMBERED_HEADING.match(text)
        if numbered:
            return (title, numbered.group(1).count(".") + 1, classify_section(title)), consumed, None
        level = self.heading_tiers[size]
        section_type = classify_section(title) if level == 1 else SectionType.OTHER
        # 首页的作者名也可能是大号粗体，摘要之前只接受能识别的章节名
        if self.sections[-1].section_type == SectionType.FRONT and section_type == SectionType.OTHER:
            return None
        return (title, level, section_type), consumed, None

    def _find_toc_target(self, normalized: str, page: int) -> "_TocTarget | None":
        if not normalized:
            return None
        for target in self.toc_targets:
            if not target.matched and abs(target.page - page) <= 1 and normalized == target.normalized:
                return target
        return None

    def _process_content(self, block: Block) -> None:
        text = block.raw_text.strip()
        if not text:
            return
        section = self.sections[-1]

        # 首页的期刊名等横幅字号很大、内容很短，不是正文
        if block.page == 1 and block.size > self.body_size * 1.4 and len(text) < 80 and section.section_type != SectionType.FRONT:
            self.stats.dropped_chars += block.char_count
            return

        if _ABSTRACT_RUN_IN.match(text) and section.section_type == SectionType.FRONT:
            self._flush_small()
            self._open_section("Abstract", 1, SectionType.ABSTRACT, block.page)
            block.lines[0].text = _ABSTRACT_RUN_IN.sub("", block.lines[0].text)
            self._add_text(block)
            return

        if _PUBLISHER_LINE.search(text) and block.page == 1:
            self.stats.dropped_chars += block.char_count
            return

        # Elsevier 的 PDF 会把同一页的浮动表格排在参考文献之后，这些内容不属于参考文献
        if section.section_type == SectionType.REFERENCES:
            if _TABLE_CAPTION.match(text) or _FIGURE_CAPTION.match(text):
                self.in_reference_float = True
                self.pending_small.append(block)
                return
            if self.in_reference_float:
                # 参考文献的续行不以 [n] 开头，所以还要看位置：表格内容必须和上一块相邻
                previous = self.pending_small[-1] if self.pending_small else None
                if (
                    previous is not None
                    and not _REFERENCE_ENTRY.match(text)
                    and _is_vertically_adjacent(previous, block)
                ):
                    self.pending_small.append(block)
                    return
                self._flush_small()
                self.in_reference_float = False

        # 摘要和参考文献在部分期刊中字号更小，但仍是这一节的正文
        if section.section_type in (SectionType.ABSTRACT, SectionType.REFERENCES):
            self._add_text(block)
            return

        if _TABLE_CAPTION.match(text) or _FIGURE_CAPTION.match(text):
            self.pending_small.append(block)
            return

        if block.size >= self.body_size * BODY_SIZE_RATIO:
            self._flush_small()
            self._add_text(block)
            return

        self.pending_small.append(block)

    def _open_section(self, title: str, level: int, section_type: SectionType, page: int) -> None:
        parents = [item for item in self.sections if item.level < level]
        parent = parents[-1] if parents else None
        path = (parent.path if parent and parent.section_type != SectionType.FRONT else []) + [title]
        # 摘要没有子章节。不继承它，否则后面的正文都会被当成摘要
        if section_type == SectionType.OTHER and parent is not None and parent.section_type not in (SectionType.FRONT, SectionType.ABSTRACT):
            section_type = parent.section_type
        self.sections.append(Section(title=title, level=level, path=path, section_type=section_type, page=page))
        self.last_text_index = None
        self.in_reference_float = False

    def _match_layout_heading(self, block: Block, text: str) -> tuple[str, int, SectionType] | None:
        """没有目录时，依靠编号、粗体和字号判断标题。"""
        if len(block.lines) > MAX_HEADING_LINES or len(text) > MAX_HEADING_CHARS:
            return None
        numbered = _NUMBERED_HEADING.match(text)
        # 粗体的编号标题可能以句号结尾，如 `4.3 Ablation Study.`
        if ends_sentence(text) and not re.search(r"\d\.$", text) and not (numbered and block.bold):
            return None
        if block.size < self.body_size * HEADING_SIZE_RATIO:
            return None

        if numbered and block.bold:
            title = strip_heading_number(text).rstrip(".")
            return title, numbered.group(1).count(".") + 1, classify_section(title)
        if numbered and numbered.group(1).count(".") >= 1 and len(block.lines) == 1:
            title = strip_heading_number(text)
            return title, numbered.group(1).count(".") + 1, classify_section(title)

        if not block.bold or digit_ratio(text) > 0.2:
            return None
        # 字母编号只出现在文末附录。否则 `A Survey of ...` 这样的标题会被当成附录 A
        in_back_matter = self.sections[-1].section_type in (SectionType.REFERENCES, SectionType.BACK_MATTER, SectionType.APPENDIX)
        lettered = _LETTERED_HEADING.match(text)
        if lettered and (in_back_matter or _LETTERED_APPENDIX.match(text)):
            depth = (lettered.group(2) or "").count(".") + 2
            return re.sub(r"^[A-Z](?:\.\d+)*\.?\s+", "", text), depth, SectionType.APPENDIX
        if _APPENDIX_HEADING.match(text):
            return text, 1, SectionType.APPENDIX
        if _BACK_MATTER_HEADING.match(text):
            return text, 1, classify_section(text)
        if self.sections[-1].section_type == SectionType.FRONT or len(block.lines) > 2:
            return None
        # 公式片段（HR）和段首小标题（`Analysis. To explore ...`）不是章节
        if len(text) < MIN_HEADING_CHARS or _RUN_IN_SENTENCE.search(text):
            return None
        size = round(block.size, 1)
        if size in self.heading_tiers:
            level = self.heading_tiers[size]
            return text, level, classify_section(text) if level == 1 else SectionType.OTHER
        # 比正文大却只出现一次的粗体，多半是图中文字
        if block.size > self.body_size * LARGER_THAN_BODY_RATIO:
            return None
        deepest = max(item.level for item in self.sections[-6:])
        return text, max(deepest, 2) + (0 if self.sections[-1].level >= 3 else 1), SectionType.OTHER

    # ---------- 正文

    def _add_text(self, block: Block) -> None:
        text = join_lines([line.text for line in block.lines], self.vocabulary)
        if not text:
            return
        section_index = len(self.sections) - 1
        last = self.paragraphs[self.last_text_index] if self.last_text_index is not None else None
        ended_with_soft_hyphen = block.lines[-1].text.endswith(SOFT_HYPHEN)
        if last is not None and last.section_index == section_index and not ends_sentence(last.text):
            # 上一段没有结束，说明是跨栏、跨页或被图表隔开的同一段
            if self.last_text_soft_hyphen:
                last.text = collapse_spaces(last.text + text)
            else:
                last.text = join_lines([last.text, text], self.vocabulary)
            last.page_end = block.page
            self.stats.merged_paragraphs += 1
            self.last_text_soft_hyphen = ended_with_soft_hyphen
            return
        self.paragraphs.append(
            Paragraph(text=text, page_start=block.page, page_end=block.page, section_index=section_index)
        )
        self.last_text_index = len(self.paragraphs) - 1
        self.last_text_soft_hyphen = ended_with_soft_hyphen

    # ---------- 表格、图注和其他小字内容

    def _flush_small(self) -> None:
        blocks, self.pending_small = self.pending_small, []
        if not blocks:
            return
        section_index = self._float_section_index()
        table_group: list[Block] = []
        has_table_caption = False
        content_before_caption = False

        def finish_group() -> None:
            nonlocal table_group, has_table_caption, content_before_caption
            if table_group:
                self._emit_small_group(table_group, has_table_caption, section_index)
            table_group = []
            has_table_caption = False
            content_before_caption = False

        for block in blocks:
            text = block.raw_text.strip()
            if _FIGURE_CAPTION.match(text):
                finish_group()
                self._emit(block, ChunkKind.CAPTION, section_index)
            elif _FOOTNOTE.match(text) and digit_ratio(text) <= 0.15:
                self._emit(block, ChunkKind.NOTE, section_index)
            elif _TABLE_CAPTION.match(text):
                if has_table_caption:
                    finish_group()
                table_group.append(block)
                has_table_caption = True
                # 标题在表格下方（如 ACL）时，标题结束当前这张表
                if content_before_caption:
                    finish_group()
            else:
                if not table_group:
                    content_before_caption = True
                table_group.append(block)
        finish_group()

    def _float_section_index(self) -> int:
        """表格和图注不归入参考文献，而是归到它前面的最后一个正文章节。"""
        index = len(self.sections) - 1
        while index > 0 and self.sections[index].section_type in (SectionType.REFERENCES, SectionType.BACK_MATTER):
            index -= 1
        return index

    def _emit_small_group(self, blocks: list[Block], has_caption: bool, section_index: int) -> None:
        # 无论标题在表格上方还是下方，都放到最前面，保证切开后每块都带标题
        blocks = sorted(blocks, key=lambda block: not _TABLE_CAPTION.match(block.raw_text.strip()))
        text = "\n".join(collapse_spaces(block.raw_text) for block in blocks)
        # 没有标题的小块，要足够长才算表格；公式下标、期刊页眉这类碎片会被排除
        if has_caption or (digit_ratio(text) > 0.2 and len(text) >= MIN_UNCAPTIONED_TABLE_CHARS):
            self.paragraphs.append(
                Paragraph(
                    text=text,
                    kind=ChunkKind.TABLE,
                    page_start=blocks[0].page,
                    page_end=blocks[-1].page,
                    section_index=section_index,
                )
            )
            return
        for block in blocks:
            if _is_sentence_like(block):
                self._emit(block, ChunkKind.NOTE, section_index)
            else:
                self.stats.dropped_chars += block.char_count

    def _emit(self, block: Block, kind: ChunkKind, section_index: int) -> None:
        self.paragraphs.append(
            Paragraph(
                text=join_lines([line.text for line in block.lines], self.vocabulary),
                kind=kind,
                page_start=block.page,
                page_end=block.page,
                section_index=section_index,
            )
        )


@dataclass
class _TocTarget:
    title: str
    normalized: str
    level: int
    page: int
    matched: bool = False


def _is_vertically_adjacent(previous: Block, current: Block) -> bool:
    """同一页内向下相邻。同一行的单元格 y 相近，跳到另一栏时 y 会回到上方。"""
    return (
        previous.page == current.page
        and current.y0 >= previous.y0 - MAX_TABLE_ROW_OVERLAP
        and current.y0 <= previous.y1 + MAX_TABLE_ROW_GAP
    )


def _is_sentence_like(block: Block) -> bool:
    text = block.raw_text
    return (
        len(text) >= 60
        and len(text.split()) / max(len(block.lines), 1) >= 5
        and bool(re.search(r"[.!?]", text))
    )


_SECTION_RULES: list[tuple[SectionType, tuple[str, ...]]] = [
    (SectionType.REFERENCES, ("references", "bibliography")),
    (SectionType.BACK_MATTER, ("acknowledg", "ethics", "declaration", "credit authorship", "data availability", "funding")),
    (SectionType.APPENDIX, ("appendix", "supplementary")),
    (SectionType.ABSTRACT, ("abstract",)),
    (SectionType.INTRODUCTION, ("introduction",)),
    (SectionType.RELATED_WORK, ("related work", "background", "literature")),
    (SectionType.CONCLUSION, ("conclusion", "concluding", "summary", "future work", "research outlook", "outlook")),
    (SectionType.DISCUSSION, ("discussion", "limitation", "error analysis", "case study")),
    (SectionType.EXPERIMENT, ("experiment", "evaluation", "result", "dataset", "ablation", "ablation")),
    (SectionType.METHOD, ("method", "approach", "framework", "proposed", "architecture", "model", "formulation")),
]


def classify_section(title: str) -> SectionType:
    lowered = title.casefold()
    for section_type, keywords in _SECTION_RULES:
        if any(keyword in lowered for keyword in keywords):
            return section_type
    return SectionType.OTHER
