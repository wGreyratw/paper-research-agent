"""解析一个论文目录，打印可抽查的质量指标，并把结果写到输出目录。

用法：python scripts/ingest_report.py data/papers --out outputs/ingest
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from deep_research_agent.ingest import ChunkKind, ingest_directory

_TERMINAL = re.compile(r"[.!?:;][\"')\]]*$")


def report(ingested) -> dict:
    chunks = ingested.chunks
    text_chunks = [chunk for chunk in chunks if chunk.kind == ChunkKind.TEXT and chunk.retrievable]
    lengths = [len(chunk.text) for chunk in chunks if chunk.kind == ChunkKind.TEXT]
    return {
        "paper_id": ingested.paper_id,
        "title": ingested.paper.title,
        "title_source": ingested.paper.title_source,
        "pages": ingested.paper.page_count,
        "heading_source": ingested.paper.stats.heading_source,
        "toc": f"{ingested.paper.stats.toc_matched}/{ingested.paper.stats.toc_entries}",
        "toc_unmatched": ingested.paper.stats.toc_unmatched,
        "sections": len(ingested.paper.sections),
        "section_types": dict(Counter(chunk.section_type.value for chunk in chunks)),
        "chunks": len(chunks),
        "kinds": dict(Counter(chunk.kind.value for chunk in chunks)),
        "retrievable": sum(chunk.retrievable for chunk in chunks),
        "text_len_median": int(statistics.median(lengths)) if lengths else 0,
        "text_len_max": max(lengths, default=0),
        "text_short_lt_100": sum(length < 100 for length in lengths),
        "not_ending_sentence": sum(not _TERMINAL.search(chunk.text) for chunk in text_chunks),
        "starting_lowercase": sum(chunk.text[0].islower() for chunk in text_chunks),
        "hard_split": sum(chunk.hard_split for chunk in chunks),
        "body_font_size": ingested.paper.stats.body_font_size,
        "repeated_lines_removed": ingested.paper.stats.repeated_lines_removed,
        "dropped_chars": ingested.paper.stats.dropped_chars,
        "merged_paragraphs": ingested.paper.stats.merged_paragraphs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("papers")
    parser.add_argument("--out", default="outputs/ingest")
    args = parser.parse_args()

    result = ingest_directory(args.papers)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, reason in result.failures.items():
        print(f"解析失败 {name}: {reason}")

    for ingested in result.papers:
        print(json.dumps(report(ingested), ensure_ascii=False, indent=1))
        path = out / f"{ingested.paper_id}_chunks.json"
        path.write_text(
            json.dumps([chunk.model_dump(mode="json") for chunk in ingested.chunks], ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    return 1 if result.failures else 0


if __name__ == "__main__":
    sys.exit(main())
