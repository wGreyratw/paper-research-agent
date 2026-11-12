"""阶段 5：审查能否发现遗漏，以及单篇全部任务的轮数和成本。

check：直接测试审查模型。构造“丢了主要结论”和“答案完整”两种状态。
papers：每篇论文跑全部任务，对比有无审查。

覆盖率是近似指标：已通过核验的结论引用了多少检索 gold 中的相关 chunk。
gold 是按检索标注的，不等于答案要点，所以只用来比较，不代表真实召回。
会产生 DeepSeek 费用。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from deep_research_agent.agent.graph import LoopConfig, run_paper_agent
from deep_research_agent.agent.models import Finding, Task, Verdict, VerdictStatus
from deep_research_agent.agent.review import Reviewer
from deep_research_agent.agent.state import active_findings
from deep_research_agent.config import load_llm_settings
from deep_research_agent.ingest import ingest_directory
from deep_research_agent.llm import LLMClient, Usage
from deep_research_agent.observe import TraceWriter, estimate_cost
from deep_research_agent.retrieval import PaperRetriever
from deep_research_agent.retrieval.local_models import CrossEncoderReranker, SentenceTransformerEncoder
from deep_research_agent.verify import Judge

ROOT = Path(__file__).resolve().parents[1]
MAIN_MARKER = "intermediate auxiliary losses"
MINOR_MARKER = "selecting more advanced methods"


def make_tasks(paper_id: str) -> list[Task]:
    templates = json.loads((ROOT / "eval" / "retrieval_queries.json").read_text(encoding="utf-8"))["templates"]
    return [
        Task(task_id=f"{paper_id}.{item['id']}", paper_id=paper_id, sub_question_id=item["id"], question=item["query"])
        for item in templates
    ]


def fake_state(items, task_id):
    findings, verdicts = {}, {}
    for index, (claim, chunk) in enumerate(items):
        finding_id = f"f{index}"
        findings[finding_id] = Finding(
            finding_id=finding_id,
            task_id=task_id,
            paper_id=chunk.paper_id,
            claim=claim,
            quote=chunk.text[:60],
            chunk_ids=[chunk.chunk_id],
            page_start=chunk.page_start,
            page_end=chunk.page_end,
        )
        verdicts[finding_id] = Verdict(finding_id=finding_id, status=VerdictStatus.SUPPORTED, reason="ok", layer="llm_judge")
    return findings, verdicts


def run_check(paper, retriever, llm, runs: int) -> Usage:
    """目标场景：实测中出现过的“放弃主要结论、只留次要结论”。"""
    task_id = f"{paper.paper_id}.future_work"
    task = Task(task_id=task_id, paper_id=paper.paper_id, sub_question_id="future_work", question="What future research directions do the authors propose?")
    main = next(chunk for chunk in paper.chunks if MAIN_MARKER in chunk.text)
    minor = next(chunk for chunk in paper.chunks if MINOR_MARKER in chunk.text)
    main_claim = ("The authors' future direction is lightweight modules trained jointly, possibly with intermediate auxiliary losses.", main)
    minor_claim = ("Selecting more advanced methods for different modules in the future is expected to improve performance.", minor)
    reviewer = Reviewer(llm, retriever)
    usage = Usage()
    cases = {
        "遗漏主要结论（应报告缺口）": ([minor_claim], True),
        "遗漏次要结论（应报告缺口）": ([main_claim], True),
        "两条都有（不应报告）": ([main_claim, minor_claim], False),
    }
    print("审查模型直接测试：")
    for name, (items, expect_gap) in cases.items():
        findings, verdicts = fake_state(items, task_id)
        outcomes = []
        for _ in range(runs):
            result = reviewer.review([task], findings, verdicts, {}, [])
            usage += result.usage
            outcomes.append(result)
        correct = sum(bool(item.gaps) == expect_gap for item in outcomes)
        print(f"  {name}: 符合预期 {correct}/{runs}", flush=True)
        for item in outcomes:
            for gap in item.gaps[:2]:
                print(f"    缺口 {gap.chunk_ids}: {gap.missing[:130]}", flush=True)
    return usage


def coverage(result, gold: dict[str, list[str]]) -> tuple[int, int]:
    cited_by_task: dict[str, set[str]] = {}
    for finding in active_findings(result.findings):
        verdict = result.verdicts.get(finding.finding_id)
        if verdict and verdict.status == VerdictStatus.SUPPORTED:
            cited_by_task.setdefault(finding.task_id, set()).update(finding.chunk_ids)
    relevant = covered = 0
    for task_id in result.task_status:
        chunks = set(gold.get(task_id, []))
        relevant += len(chunks)
        covered += len(chunks & cited_by_task.get(task_id, set()))
    return covered, relevant


def run_papers(papers, retrievers, llm, gold, runs, out, config: LoopConfig) -> list[dict]:
    judge = Judge(llm)
    summaries = []
    for paper in papers:
        retriever = retrievers[paper.paper_id]
        tasks = make_tasks(paper.paper_id)
        for use_review in (False, True):
            for index in range(1, runs + 1):
                label = f"{paper.paper_id}_{'review' if use_review else 'noreview'}_{index}"
                trace_path = out / f"{label}.jsonl"
                trace_path.unlink(missing_ok=True)
                result = run_paper_agent(
                    paper.paper_id,
                    paper.paper.title,
                    tasks,
                    paper.chunks,
                    retriever,
                    llm,
                    judge,
                    config,
                    TraceWriter(trace_path),
                    Reviewer(llm, retriever) if use_review else None,
                )
                covered, relevant = coverage(result, gold)
                active = active_findings(result.findings)
                supported = sum(
                    1 for item in active if item.finding_id in result.verdicts and result.verdicts[item.finding_id].status == VerdictStatus.SUPPORTED
                )
                statuses: dict[str, int] = {}
                for status in result.task_status.values():
                    statuses[status.value] = statuses.get(status.value, 0) + 1
                summary = {
                    "label": label,
                    "paper": paper.paper_id,
                    "review": use_review,
                    "stop": result.stop_reason,
                    "statuses": statuses,
                    "turns": result.turns,
                    "reviews": result.reviews,
                    "gate_rejections": result.gate_rejections,
                    "unresolved_gaps": len(result.unresolved_gaps),
                    "findings_active": len(active),
                    "supported": supported,
                    "covered": covered,
                    "relevant": relevant,
                    "calls": result.usage.calls,
                    "prompt_tokens": result.usage.prompt_tokens,
                    "completion_tokens": result.usage.completion_tokens,
                    "cache_hit_rate": result.usage.cache_hit_rate,
                    "cost": estimate_cost(result.usage),
                    "latency": result.usage.latency_seconds,
                }
                summaries.append(summary)
                print(
                    f"[{label}] {summary['stop']} {statuses} | turns={summary['turns']} reviews={summary['reviews']} rejections={summary['gate_rejections']} "
                    f"unresolved={summary['unresolved_gaps']} | supported={supported}/{len(active)} gold覆盖={covered}/{relevant} | calls={summary['calls']} "
                    f"tokens={summary['prompt_tokens']}+{summary['completion_tokens']} cache={summary['cache_hit_rate']:.0%} ${summary['cost']:.4f} {summary['latency']:.0f}s",
                    flush=True,
                )
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="all", choices=["check", "papers", "all"])
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--check-runs", type=int, default=5)
    parser.add_argument("--max-turns", type=int, default=LoopConfig.max_turns)
    parser.add_argument("--max-cost", type=float, default=LoopConfig.max_cost_usd)
    parser.add_argument("--out", default="outputs/agent_runs/stage5")
    args = parser.parse_args()

    papers = ingest_directory(ROOT / "data" / "papers").papers
    encoder = SentenceTransformerEncoder()
    reranker = CrossEncoderReranker()
    llm = LLMClient(load_llm_settings())
    retrievers = {
        paper.paper_id: PaperRetriever(paper.chunks, encoder, reranker, cache_dir=ROOT / "storage" / "index" / paper.paper.doc_id)
        for paper in papers
    }
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    if args.mode in ("check", "all"):
        target = next(paper for paper in papers if paper.paper_id == "paper_002")
        usage = run_check(target, retrievers["paper_002"], llm, args.check_runs)
        print(f"  审查测试用量：{usage.calls} 次，估算 ${estimate_cost(usage):.4f}\n", flush=True)

    if args.mode in ("papers", "all"):
        gold = json.loads((ROOT / "eval" / "retrieval_gold.json").read_text(encoding="utf-8"))["relevant"]
        config = LoopConfig(max_turns=args.max_turns, max_cost_usd=args.max_cost)
        summaries = run_papers(papers, retrievers, llm, gold, args.runs, out, config)
        (out / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=1), encoding="utf-8")
        for use_review in (False, True):
            rows = [row for row in summaries if row["review"] == use_review]
            count = max(len(rows), 1)
            print(
                f"{'有审查' if use_review else '无审查'}：平均轮数 {sum(r['turns'] for r in rows) / count:.1f}，平均成本 ${sum(r['cost'] for r in rows) / count:.4f}，"
                f"平均调用耗时 {sum(r['latency'] for r in rows) / count:.0f}s，最大提示 token {max((r['prompt_tokens'] for r in rows), default=0)}，"
                f"gold 覆盖 {sum(r['covered'] for r in rows)}/{sum(r['relevant'] for r in rows)}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
