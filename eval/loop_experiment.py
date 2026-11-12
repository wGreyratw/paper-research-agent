"""阶段 4 检查点：真实 LLM 能否在单任务上正确使用工具，并解决旧项目的真实错误。

两种场景：
- normal：V2 的正常切分，句子完整。
- truncated：在 `intermediat` 处人为切开 chunk，复现旧项目的切断问题，
  检验 Agent 能否靠读取相邻内容和核验失败来自行修正。

会产生 DeepSeek 费用。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from deep_research_agent.agent.graph import LoopConfig, run_paper_agent
from deep_research_agent.agent.models import Task, TaskStatus, VerdictStatus
from deep_research_agent.agent.state import active_findings
from deep_research_agent.config import load_llm_settings
from deep_research_agent.ingest import ingest_directory
from deep_research_agent.llm import LLMClient, Usage
from deep_research_agent.observe import TraceWriter, estimate_cost
from deep_research_agent.retrieval import PaperRetriever
from deep_research_agent.retrieval.local_models import CrossEncoderReranker, SentenceTransformerEncoder
from deep_research_agent.verify import Judge

ROOT = Path(__file__).resolve().parents[1]
PAPER_ID = "paper_002"
QUESTION = "What future research directions does this paper propose?"
CUT_AFTER = "possibly incorporating intermediat"
TASK_ID = f"{PAPER_ID}.future_work"


def truncate_chunks(chunks):
    """在目标句中间切开 chunk，其余不变。"""
    result = []
    for chunk in chunks:
        position = chunk.text.find(CUT_AFTER)
        if position < 0:
            result.append(chunk.model_copy(update={"order": len(result) + 1}))
            continue
        cut = position + len(CUT_AFTER)
        result.append(chunk.model_copy(update={"text": chunk.text[:cut], "order": len(result) + 1}))
        result.append(
            chunk.model_copy(update={"chunk_id": f"{chunk.chunk_id}b", "text": chunk.text[cut:], "order": len(result) + 1})
        )
    if len(result) != len(chunks) + 1:
        raise SystemExit("没有找到要切开的句子")
    return result


def summarize(scenario, index, result, trace_path) -> dict:
    active = active_findings(result.findings)
    supported = [f for f in active if f.finding_id in result.verdicts and result.verdicts[f.finding_id].status == VerdictStatus.SUPPORTED]
    text = " ".join(f.claim.lower() for f in supported)
    events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    tools = [event["tool"] for event in events if event["event"] == "tool_call"]
    neighbor_reads = sum(
        1 for event in events if event["event"] == "tool_call" and event["tool"] == "read_chunk" and event["args"].get("neighbors", 0) > 0
    )
    first_reads_next = any(
        event["event"] == "tool_call" and event["tool"] == "read_chunk" and str(event["args"].get("chunk_id", "")).endswith("b") for event in events
    )
    return {
        "scenario": scenario,
        "run": index,
        "stop": result.stop_reason,
        "status": result.task_status[TASK_ID].value,
        "turns": result.turns,
        "tool_counts": {name: tools.count(name) for name in sorted(set(tools))},
        "neighbor_reads": neighbor_reads,
        "read_second_half": first_reads_next,
        "findings_total": len(result.findings),
        "findings_replaced": len(result.findings) - len(active),
        "verdicts": {f.claim: result.verdicts[f.finding_id].status.value for f in active if f.finding_id in result.verdicts},
        "rejected": [
            {"claim": f.claim, "status": v.status.value, "reason": v.reason}
            for f in result.findings.values()
            for v in [result.verdicts.get(f.finding_id)]
            if v is not None and v.status != VerdictStatus.SUPPORTED
        ],
        "correct_losses": "auxiliary loss" in text,
        "wrong_training": "intermediate training" in text,
        "calls": result.usage.calls,
        "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": result.usage.completion_tokens,
        "reasoning_tokens": result.usage.reasoning_tokens,
        "cache_hit_rate": result.usage.cache_hit_rate,
        "cost": estimate_cost(result.usage),
        "latency": result.usage.latency_seconds,
    }


def check_judge_on_truncated_evidence(judge: Judge, section: str, runs: int) -> None:
    """模型若只读到半句话并写错，判定模型能否拦住？Agent 循环未必会走到这条路径，所以直接测试。"""
    evidence = (
        "In the future, our research direction is to strive for optimal performance while designing each "
        "module in a lightweight style and training them in conjunction, possibly incorporating intermediat"
    )
    quote = "training them in conjunction, possibly incorporating intermediat"
    claims = {
        "旧项目的真实错误": "Incorporate intermediate training of modules.",
        "猜测后半句": "The authors plan to incorporate intermediate supervision during joint training.",
        "只写可见部分（应通过）": "The authors plan to train the modules in conjunction.",
    }
    print("判定模型直接测试（证据被切断）：")
    for name, claim in claims.items():
        statuses = [judge.judge(claim, quote, evidence, section) for _ in range(runs)]
        print(f"  {name}: {[item.status.value for item in statuses]}", flush=True)
        print(f"    原因示例：{statuses[0].reason[:150]}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--scenarios", default="normal,truncated")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--out", default="outputs/agent_runs/stage4")
    args = parser.parse_args()

    papers = {paper.paper_id: paper for paper in ingest_directory(ROOT / "data" / "papers").papers}
    paper = papers[PAPER_ID]
    encoder = SentenceTransformerEncoder()
    reranker = CrossEncoderReranker()
    llm = LLMClient(load_llm_settings())
    judge = Judge(llm)
    tasks = [Task(task_id=TASK_ID, paper_id=PAPER_ID, sub_question_id="future_work", question=QUESTION)]
    config = LoopConfig(thinking=args.thinking)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    check_judge_on_truncated_evidence(judge, "Conclusion > Limitations", args.runs)

    summaries = []
    for scenario in args.scenarios.split(","):
        chunks = paper.chunks if scenario == "normal" else truncate_chunks(paper.chunks)
        retriever = PaperRetriever(chunks, encoder, reranker)
        for index in range(1, args.runs + 1):
            suffix = "_thinking" if args.thinking else ""
            trace_path = out / f"{scenario}{suffix}_{index}.jsonl"
            trace_path.unlink(missing_ok=True)
            result = run_paper_agent(
                PAPER_ID, paper.paper.title, tasks, chunks, retriever, llm, judge, config, TraceWriter(trace_path)
            )
            summary = summarize(scenario, index, result, trace_path)
            summaries.append(summary)
            print(
                f"[{scenario} {index}] {summary['stop']} | {summary['status']} | turns={summary['turns']} | tools={summary['tool_counts']} | "
                f"neighbors={summary['neighbor_reads']} readB={summary['read_second_half']} | replaced={summary['findings_replaced']} | "
                f"losses={summary['correct_losses']} wrong={summary['wrong_training']} | calls={summary['calls']} "
                f"tokens={summary['prompt_tokens']}+{summary['completion_tokens']} cache={summary['cache_hit_rate']} ${summary['cost']:.4f} {summary['latency']:.0f}s",
                flush=True,
            )
            for claim, status in summary["verdicts"].items():
                print(f"    {status}: {claim}", flush=True)
            for item in summary["rejected"]:
                print(f"    [未通过 {item['status']}] {item['claim']} -> {item['reason'][:130]}", flush=True)

    total = sum(item["cost"] for item in summaries)
    print(f"\n合计 {len(summaries)} 次运行，估算成本 ${total:.4f}")
    (out / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
