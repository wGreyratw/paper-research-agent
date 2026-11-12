"""从 trace 计算同一次运行内，审查前后的 gold 覆盖变化。

不同运行之间的覆盖波动很大（相同代码无审查时单篇为 5 到 14），
组间对比看不出审查的作用；同一次运行前后对比可以排除这部分波动。
不调用 LLM，只读取 paper_experiment.py 写出的 trace。
覆盖率仍是近似指标：gold 按检索标注，不等于答案要点。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replay(rows: list[dict], gold: dict[str, list[str]]) -> tuple[int, int, int, int]:
    """返回 (审查前覆盖, 最终覆盖, 审查前已通过结论数, 最终已通过结论数)。"""
    findings: dict[str, dict] = {}
    verdicts: dict[str, str] = {}
    snapshot: tuple[int, int] | None = None

    def measure() -> tuple[int, int]:
        superseded = {item["supersedes"] for item in findings.values() if item.get("supersedes")}
        cited: set[tuple[str, str]] = set()
        supported = 0
        for finding_id, item in findings.items():
            if finding_id not in superseded and verdicts.get(finding_id) == "supported":
                supported += 1
                cited.update((item["task_id"], chunk_id) for chunk_id in item["chunk_ids"])
        covered = sum(1 for task_id, chunks in gold.items() for chunk_id in chunks if (task_id, chunk_id) in cited)
        return covered, supported

    for row in rows:
        if row["event"] == "review" and snapshot is None:
            snapshot = measure()
        if row["event"] != "tool_call":
            continue
        output = json.loads(row["output"]) if isinstance(row.get("output"), str) else {}
        if not output.get("ok"):
            continue
        if row["tool"] == "save_finding":
            findings[output["finding_id"]] = row["args"]
        elif row["tool"] == "verify_claim":
            verdicts[output["finding_id"]] = output["status"]
    final = measure()
    before = snapshot or final
    return before[0], final[0], before[1], final[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="outputs/agent_runs/stage5_fix")
    args = parser.parse_args()
    all_gold = json.loads((ROOT / "eval" / "retrieval_gold.json").read_text(encoding="utf-8"))["relevant"]
    totals = [0, 0, 0]
    for path in sorted((ROOT / args.runs_dir).glob("*_review_*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        paper_id = path.name.split("_review_")[0]
        gold = {task_id: chunks for task_id, chunks in all_gold.items() if task_id.startswith(f"{paper_id}.")}
        before, after, supported_before, supported_after = replay(rows, gold)
        relevant = sum(len(chunks) for chunks in gold.values())
        print(f"{path.stem}: gold 覆盖 {before} -> {after} / {relevant}，已通过结论 {supported_before} -> {supported_after}")
        totals[0] += before
        totals[1] += after
        totals[2] += relevant
    print(f"合计：gold 覆盖 {totals[0]} -> {totals[1]} / {totals[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
