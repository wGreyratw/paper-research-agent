"""用当前的回答校验重判已有运行里通过校验的句子，看逐句和整体检查会移除什么。

这里只重判校验这一步，不重新规划、查询和综合，所以不能代替完整评测。
重判会产生少量费用。每个运行目录的结果单独保存，中断后可以续跑。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from deep_research_agent.agent.models import Finding
from deep_research_agent.config import load_llm_settings
from deep_research_agent.llm import LLMClient
from deep_research_agent.observe import estimate_cost
from deep_research_agent.synthesis.answer import Statement
from deep_research_agent.synthesis.validate import AnswerChecker, AnswerValidator

ROOT = Path(__file__).resolve().parents[1]


def load_run(run_dir: Path) -> tuple[str, list[Statement], list[Finding]]:
    question = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))["question"]
    statements = []
    for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["event"] == "validate_statement" and row["accepted"]:
            statements.append(Statement(text=row["text"], kind=row["kind"], finding_ids=row["finding_ids"], sub_question_id=row.get("sub_question_id", "unknown")))
    data = json.loads((run_dir / "findings.json").read_text(encoding="utf-8"))
    return question, statements, [Finding(**item) for item in data["findings"].values()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="运行目录")
    parser.add_argument("--out", default="outputs/relevance_replay")
    parser.add_argument("--max-total-cost", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--question", help="换成这些论文回答不了的问题，检查回答是否会拒答")
    args = parser.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    llm = LLMClient(load_llm_settings())
    validator = AnswerValidator(llm, max_workers=args.workers)
    checker = AnswerChecker(llm)
    spent = 0.0
    for run in args.runs:
        run_dir = Path(run)
        target = out / f"{run_dir.parent.name}__{run_dir.name}.json"
        if target.exists():
            print(f"跳过已有结果 {run_dir.name}", flush=True)
            continue
        question, statements, findings = load_run(run_dir)
        question = args.question or question
        checked, usage = validator.validate(question, statements, findings)
        kept = [item.statement for item in checked if item.accepted]
        check = None
        if kept:
            result, check_usage = checker.check(question, kept)
            usage += check_usage
            check = {"answers": result.answers, "reason": result.reason, "available": result.available}
        cost = estimate_cost(usage)
        spent += cost
        rows = [{"text": item.statement.text, "kind": item.statement.kind, "accepted": item.accepted, "layer": item.layer, "reason": item.reason} for item in checked]
        target.write_text(json.dumps({"run": str(run_dir), "question": question, "cost": cost, "answer_check": check, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        off_topic = sum(row["layer"] == "relevance" for row in rows)
        rejected = sum(not row["accepted"] for row in rows) - off_topic
        verdict = "无句子" if check is None else ("回答了" if check["answers"] else "没回答")
        print(f"{run_dir.name}: {len(rows)} 句，不切题 {off_topic}，其他未通过 {rejected}，保留 {len(kept)}，整体 {verdict}，${cost:.4f}，累计 ${spent:.3f}", flush=True)
        if check and not check["answers"]:
            print(f"  原因: {check['reason']}", flush=True)
        if spent > args.max_total_cost:
            print(f"累计成本超过 ${args.max_total_cost}，停止。", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
