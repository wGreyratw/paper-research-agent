"""用真实论文原文运行对抗样本，统计每一层的拦截情况。

--no-llm 只跑代码硬校验，不产生费用；默认会调用判定模型。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from deep_research_agent.agent.models import VerdictStatus
from deep_research_agent.config import load_llm_settings
from deep_research_agent.ingest import ingest_directory
from deep_research_agent.llm import LLMClient, Usage
from deep_research_agent.observe import estimate_cost
from deep_research_agent.verify import Judge, build_evidence_context, quote_in_text, run_hard_checks

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("true", "negated", "number", "fabricated")
"""按引用分组的样本格式。另一种格式每行一条结论，类型写在 kind 里。"""


def locate_chunk(chunks, quote: str):
    return next((chunk for chunk in chunks if chunk.retrievable and quote_in_text(quote, chunk.text)), None)


def evaluate_one(sample_index, variant, claim, quote, text, judge):
    failure = run_hard_checks(claim, quote, text)
    if failure:
        return {"sample": sample_index, "variant": variant, "claim": claim, "layer": "hard_check", "status": "unsupported", "reason": failure.reason, "usage": Usage()}
    if judge is None:
        return {"sample": sample_index, "variant": variant, "claim": claim, "layer": "none", "status": "passed_hard_check", "reason": "", "usage": Usage()}
    result = judge.judge(claim, quote, build_evidence_context(quote, text))
    return {"sample": sample_index, "variant": variant, "claim": claim, "layer": "llm_judge", "status": result.status.value, "reason": result.reason, "usage": result.usage}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", default="data/papers")
    parser.add_argument("--samples", default="eval/adversarial_samples.json")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--out", default="outputs/eval/adversarial_results.json")
    args = parser.parse_args()

    samples = json.loads((ROOT / args.samples).read_text(encoding="utf-8"))["samples"]
    corpus = {paper.paper_id: paper.chunks for paper in ingest_directory(args.papers).papers}
    judge = None if args.no_llm else Judge(LLMClient(load_llm_settings()))

    jobs = []
    for index, sample in enumerate(samples):
        chunk = locate_chunk(corpus[sample["paper"]], sample["quote"])
        if chunk is None:
            print(f"引用未找到（样本 {index}）：{sample['quote']}")
            return 2
        if "kind" in sample:
            jobs.append((index, sample["kind"], sample["claim"], sample["quote"], chunk.text, judge))
        for variant in VARIANTS:
            if variant in sample:
                jobs.append((index, variant, sample[variant], sample["quote"], chunk.text, judge))

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda job: evaluate_one(*job), jobs))

    totals = defaultdict(lambda: defaultdict(int))
    usage = Usage()
    for result in results:
        totals[result["variant"]][result["status"]] += 1
        totals[result["variant"]][f"layer:{result['layer']}"] += 1
        usage += result["usage"]

    print(f"样本数：{len(results)}（基于 {len(samples)} 条真实引用）")
    passing = {"supported", "passed_hard_check"}
    for variant in sorted({result["variant"] for result in results}, key=lambda name: (name != "true", name)):
        rows = [result for result in results if result["variant"] == variant]
        passed = sum(result["status"] in passing for result in rows)
        hard = sum(result["layer"] == "hard_check" for result in rows)
        print(
            f"{variant:<11} 共 {len(rows):>2} | 判为通过 {passed:>2} | 硬校验拦截 {hard:>2} | "
            f"partial {sum(r['status'] == VerdictStatus.PARTIAL.value for r in rows):>2} | "
            f"unsupported {sum(r['status'] == VerdictStatus.UNSUPPORTED.value for r in rows):>2}"
        )
    print("\n判定错误：")
    for result in results:
        wrong = (result["variant"] == "true") != (result["status"] in passing)
        if wrong:
            print(f"  [{result['variant']}] {result['status']} | {result['claim']} | {result['reason'][:110]}")
    print(f"\n用量：{usage.calls} 次调用，提示 {usage.prompt_tokens}，输出 {usage.completion_tokens}（思考 {usage.reasoning_tokens}），缓存命中 {usage.cache_hit_tokens}，估算成本 ${estimate_cost(usage):.4f}，累计调用耗时 {usage.latency_seconds:.1f}s")

    output = ROOT / args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    serializable = [{key: value for key, value in result.items() if key != "usage"} for result in results]
    output.write_text(json.dumps(serializable, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
