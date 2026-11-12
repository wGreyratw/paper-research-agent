"""检查回答的每句话能否追溯到原文。不调用 LLM，只读取一次运行的输出。

追溯路径：answer.md 的引用 → 已通过核验的结论 → 原文引用确实在所引 chunk 中
→ 轨迹里有对应的保存和核验记录。这里只检查链路完整，不判断句子本身是否正确。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from deep_research_agent.ingest import ingest_directory
from deep_research_agent.verify import quote_in_text

CITATION = re.compile(r"(paper_\d+) 第 (\d+)(?:–(\d+))? 页 `(f_[A-Za-z0-9_]+)`")


def check_run(run_dir: Path, chunk_text: dict[str, str]) -> tuple[int, int, list[str]]:
    """返回 (回答句子数, 引用数, 问题列表)。"""
    answer = (run_dir / "answer.md").read_text(encoding="utf-8")
    data = json.loads((run_dir / "findings.json").read_text(encoding="utf-8"))
    findings, verdicts = data["findings"], data["verdicts"]

    saved: set[str] = set()
    verified: dict[str, str] = {}
    for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["event"] != "tool_call" or not isinstance(row.get("output"), str):
            continue
        output = json.loads(row["output"])
        if output.get("ok") and row["tool"] == "save_finding":
            saved.add(output["finding_id"])
        elif output.get("ok") and row["tool"] == "verify_claim":
            verified[output["finding_id"]] = output["status"]

    problems: list[str] = []
    statements = citations = 0
    for line in answer.splitlines():
        if not line.startswith("- "):
            continue
        cited = CITATION.findall(line)
        if not cited:
            if line.rstrip().endswith("]"):
                problems.append(f"句子的引用格式无法解析：{line[:80]}")
            # 未找到和待复核部分的列表项不以结论的形式陈述内容，没有引用
            continue
        statements += 1
        for paper_id, page_start, page_end, finding_id in cited:
            citations += 1
            finding = findings.get(finding_id)
            if finding is None:
                problems.append(f"{finding_id}: 不在 findings.json 中")
                continue
            if verdicts.get(finding_id, {}).get("status") != "supported":
                problems.append(f"{finding_id}: 核验状态不是 supported")
            if finding_id not in saved:
                problems.append(f"{finding_id}: 轨迹中没有保存记录")
            if verified.get(finding_id) != "supported":
                problems.append(f"{finding_id}: 轨迹中最后的核验结果不是 supported")
            text = " ".join(chunk_text.get(chunk_id, "") for chunk_id in finding["chunk_ids"])
            joined = "".join(chunk_text.get(chunk_id, "") for chunk_id in finding["chunk_ids"])
            if not (quote_in_text(finding["quote"], text) or quote_in_text(finding["quote"], joined)):
                problems.append(f"{finding_id}: 原文引用不在所引 chunk 中")
            if paper_id != finding["paper_id"]:
                problems.append(f"{finding_id}: 引用的论文和结论不一致")
            if (int(page_start), int(page_end or page_start)) != (finding["page_start"], finding["page_end"]):
                problems.append(f"{finding_id}: 引用的页码和结论不一致")
    return statements, citations, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="运行目录")
    parser.add_argument("--papers", default="data/papers")
    args = parser.parse_args()
    chunk_text = {chunk.chunk_id: chunk.text for paper in ingest_directory(args.papers).papers for chunk in paper.chunks}
    failed = False
    for run in args.runs:
        statements, citations, problems = check_run(Path(run), chunk_text)
        print(f"{run}: {statements} 句，{citations} 处引用，{len(problems)} 个问题")
        for problem in problems:
            print(f"  {problem}")
        failed = failed or bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
