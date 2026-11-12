"""把一个目录的 PDF 解析并切分。单篇失败不影响其他论文。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunker import ChunkingConfig, chunk_paper
from .models import Chunk, ParsedPaper
from .parser import PdfParseError, parse_pdf


@dataclass(frozen=True)
class IngestedPaper:
    paper_id: str
    paper: ParsedPaper
    chunks: list[Chunk]


@dataclass(frozen=True)
class IngestResult:
    papers: list[IngestedPaper]
    failures: dict[str, str]


def ingest_pdf(path: str | Path, paper_id: str, config: ChunkingConfig | None = None) -> IngestedPaper:
    paper = parse_pdf(path)
    return IngestedPaper(paper_id=paper_id, paper=paper, chunks=chunk_paper(paper, paper_id, config))


def ingest_directory(directory: str | Path, config: ChunkingConfig | None = None) -> IngestResult:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"论文目录不存在：{root}")

    papers: list[IngestedPaper] = []
    failures: dict[str, str] = {}
    for path in sorted(root.glob("*.pdf")):
        # 短 ID 只在本次语料内有效，稳定标识是内容哈希 doc_id
        paper_id = f"paper_{len(papers) + 1:03d}"
        try:
            papers.append(ingest_pdf(path, paper_id, config))
        except PdfParseError as error:
            failures[path.name] = str(error)
    return IngestResult(papers=papers, failures=failures)
