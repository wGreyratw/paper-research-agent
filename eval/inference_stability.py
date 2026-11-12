"""重复判定推断句，看通过率和波动。

样本来自 eval/inference_samples.json，也可以加上已有运行里的推断句。
每句判定多次：同一句结果不一致就算波动。会产生少量费用，结果写入 outputs/inference_stability。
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
from deep_research_agent.synthesis.validate import AnswerValidator

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "eval" / "inference_samples.json"


def labeled_samples() -> list[dict]:
    return json.loads(SAMPLES.read_text(encoding="utf-8"))["samples"]


def run_samples(run_dir: Path) -> list[dict]:
    """运行里所有到达判定模型的推断句，包括当时未通过的。"""
    question = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))["question"]
    findings = json.loads((run_dir / "findings.json").read_text(encoding="utf-8"))["findings"]
    samples = []
    for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["event"] == "validate_statement" and row["kind"] == "inference" and row["layer"] != "code":
            samples.append({"id": f"{run_dir.name}:{len(samples)}", "expected": None, "question": question, "text": row["text"], "findings": [findings[item] for item in row["finding_ids"]]})
    return samples


def judge_sample(validator: AnswerValidator, sample: dict, repeats: int) -> tuple[list[str], float]:
    findings = [Finding(**item) for item in sample["findings"]]
    statement = Statement(text=sample["text"], kind="inference", finding_ids=[item.finding_id for item in findings], sub_question_id="sq")
    checked, usage = validator.validate(sample["question"], [statement] * repeats, findings)
    return [item.reason.split(":", 1)[0] if item.layer != "code" else "code" for item in checked], estimate_cost(usage)


def summarize(rows: list[dict]) -> dict:
    def group(expected):
        selected = [row for row in rows if row["expected"] == expected]
        verdicts = [verdict for row in selected for verdict in row["verdicts"]]
        return {
            "statements": len(selected),
            "judgements": len(verdicts),
            "passed": sum(verdict == "supported" for verdict in verdicts),
            "unstable_statements": sum(len({verdict == "supported" for verdict in row["verdicts"]}) > 1 for row in selected),
        }

    return {"good": group("good"), "bad": group("bad"), "real": group(None)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--runs", nargs="*", default=[], help="额外加入这些运行里的推断句")
    parser.add_argument("--max-total-cost", type=float, default=1.0)
    args = parser.parse_args()

    target = ROOT / "outputs" / "inference_stability" / f"{args.label}.json"
    if target.exists():
        print(f"结果已存在：{target}", file=sys.stderr)
        return 1
    samples = labeled_samples()
    for run in args.runs:
        samples.extend(run_samples(Path(run)))
    validator = AnswerValidator(LLMClient(load_llm_settings()), max_workers=8)
    rows = []
    spent = 0.0
    for sample in samples:
        verdicts, cost = judge_sample(validator, sample, args.repeats)
        spent += cost
        rows.append({"id": sample["id"], "expected": sample["expected"], "question": sample["question"], "text": sample["text"], "verdicts": verdicts})
        if spent > args.max_total_cost:
            print(f"累计成本超过 ${args.max_total_cost}，停止。", file=sys.stderr)
            break
    summary = summarize(rows)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"summary": summary, "cost": spent, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(f"${spent:.3f}")
    for row in rows:
        if row["expected"] == "good" and "supported" not in row["verdicts"] or row["expected"] == "bad" and "supported" in row["verdicts"]:
            print("判错", row["id"], row["verdicts"], row["text"][:90])
    return 0


if __name__ == "__main__":
    sys.exit(main())
