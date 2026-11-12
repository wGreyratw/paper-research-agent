"""对一批本地论文回答一个研究问题。会产生 DeepSeek 费用。"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from deep_research_agent.agent.graph import LoopConfig
from deep_research_agent.agent.plan import PlanningError
from deep_research_agent.agent.research import ResearchConfig, run_research
from deep_research_agent.config import load_llm_settings
from deep_research_agent.ingest import ingest_directory
from deep_research_agent.llm import LLMClient
from deep_research_agent.observe import estimate_cost
from deep_research_agent.retrieval import PaperRetriever
from deep_research_agent.retrieval.local_models import CrossEncoderReranker, SentenceTransformerEncoder

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", default="data/papers", help="PDF 目录")
    parser.add_argument("--question", required=True)
    parser.add_argument("--out", default=None, help="输出目录，默认 outputs/run_<时间>")
    parser.add_argument("--no-review", action="store_true", help="不做单篇覆盖度审查")
    parser.add_argument("--max-turns", type=int, default=LoopConfig.max_turns)
    parser.add_argument("--max-cost", type=float, default=LoopConfig.max_cost_usd, help="单篇估算成本上限（美元）")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--followups", type=int, default=2, help="回答审查最多追加几轮任务，0 表示不做回答审查")
    args = parser.parse_args()

    ingested = ingest_directory(args.papers)
    for name, reason in ingested.failures.items():
        print(f"跳过 {name}：{reason}", file=sys.stderr)
    if not ingested.papers:
        print("没有可用的论文", file=sys.stderr)
        return 1

    encoder = SentenceTransformerEncoder()
    reranker = CrossEncoderReranker()
    retrievers = {
        item.paper_id: PaperRetriever(item.chunks, encoder, reranker, cache_dir=ROOT / "storage" / "index" / item.paper.doc_id)
        for item in ingested.papers
    }
    out = Path(args.out) if args.out else ROOT / "outputs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    config = ResearchConfig(
        loop=LoopConfig(max_turns=args.max_turns, max_cost_usd=args.max_cost),
        max_parallel_papers=args.parallel,
        use_review=not args.no_review,
        max_followup_rounds=args.followups,
    )
    try:
        report = run_research(
            args.question,
            ingested.papers,
            retrievers,
            LLMClient(load_llm_settings()),
            out,
            config,
            ingested.failures,
        )
    except (PlanningError, FileExistsError) as error:
        print(error, file=sys.stderr)
        return 1

    usage = report.total_usage
    print(
        f"完成：{len(report.accepted)}/{len(report.checked)} 句通过校验，{len(report.merged.supported)} 条已核验结论，"
        f"{usage.calls} 次调用，估算 ${estimate_cost(usage):.4f}，用时 {report.wall_seconds:.0f}s\n回答：{out / 'answer.md'}"
    )
    if report.answer_error:
        print(f"注意：{report.answer_error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
