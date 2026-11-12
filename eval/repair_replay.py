"""看推断句的改写效果：判为部分支持的句子改写后能否通过校验，内容是否正确。

样本来自 eval/inference_samples.json 和已有运行里的推断句。改写前后的句子都写入文件，
需要人工阅读：通过校验不等于改写正确。会产生少量费用。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from deep_research_agent.agent.models import Finding
from deep_research_agent.config import load_llm_settings
from deep_research_agent.llm import LLMClient
from deep_research_agent.observe import estimate_cost
from deep_research_agent.synthesis.answer import Statement
from deep_research_agent.synthesis.validate import AnswerValidator, StatementRepairer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("inference_stability", ROOT / "eval" / "inference_stability.py")
stability = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stability)


def run_findings(run_dir: Path) -> list[Finding]:
    data = json.loads((run_dir / "findings.json").read_text(encoding="utf-8"))
    return [Finding(**item) for key, item in data["findings"].items() if data["verdicts"].get(key, {}).get("status") == "supported"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--max-total-cost", type=float, default=1.0)
    args = parser.parse_args()

    target = ROOT / "outputs" / "repair_replay" / f"{args.label}.json"
    if target.exists():
        print(f"结果已存在：{target}", file=sys.stderr)
        return 1
    llm = LLMClient(load_llm_settings())
    validator = AnswerValidator(llm, max_workers=4)
    repairer = StatementRepairer(llm, validator, max_repairs=1)
    groups = [(sample, [Finding(**item) for item in sample["findings"]]) for sample in stability.labeled_samples()]
    for run in args.runs:
        pool = run_findings(Path(run))
        groups.extend((sample, pool) for sample in stability.run_samples(Path(run)))

    rows = []
    spent = 0.0
    for sample, pool in groups:
        cited = [item["finding_id"] for item in sample["findings"]]
        statement = Statement(text=sample["text"], kind="inference", finding_ids=cited, sub_question_id="sq")
        available = pool + [Finding(**item) for item in sample["findings"] if item["finding_id"] not in {finding.finding_id for finding in pool}]
        checked, usage = validator.validate(sample["question"], [statement], available)
        result, attempts, repair_usage = repairer.repair(sample["question"], checked, available, {"sq"})
        spent += estimate_cost(usage) + estimate_cost(repair_usage)
        rows.append(
            {
                "id": sample["id"],
                "expected": sample["expected"],
                "question": sample["question"],
                "original": sample["text"],
                "first": checked[0].reason,
                "rewritten": attempts[0].rewritten if attempts else None,
                "accepted": result[0].accepted,
                "repaired": bool(attempts and attempts[0].accepted),
                "final": attempts[0].reason if attempts else checked[0].reason,
            }
        )
        if spent > args.max_total_cost:
            print(f"累计成本超过 ${args.max_total_cost}，停止。", file=sys.stderr)
            break
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"cost": spent, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    for expected in ("good", "bad", None):
        selected = [row for row in rows if row["expected"] == expected]
        print(expected, "共", len(selected), "首次通过", sum(row["first"].startswith("supported") for row in selected), "尝试改写", sum(row["rewritten"] is not None for row in selected), "改写后通过", sum(row["repaired"] for row in selected))
    print(f"${spent:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
