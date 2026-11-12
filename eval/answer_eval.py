"""回答评测：跑留出集的问题，用固定规则给要点覆盖打分，并抽样复核引用。

子命令：
  run      运行问题集（产生费用），结果写入 outputs/eval/<标记>/<问题>_<次序>
  score    对已有结果打分，不调用模型
  audit    抽样已通过校验的句子，写出 CSV 供人工判断引用是否正确
  review   把 gold 导出成 CSV，供作者复核

要点用关键词规则匹配，评分不依赖模型，结果可复现。关键词可能漏判换了说法的句子，
所以漏掉的要点都会列出来供人工确认，不会自动算对。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "eval" / "answer_questions.json"


def gold_hash(path: Path = QUESTIONS) -> str:
    """评分时记录 gold 的哈希，确认结果对应的是冻结后的版本。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def run_is_valid(run_dir: Path) -> bool:
    """运行没有写完，或有论文因错误中断时，结果不能计入成绩。"""
    metrics_path = run_dir / "run_metrics.json"
    if not metrics_path.exists():
        return False
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return not any(str(paper.get("stop_reason", "")).startswith("error") for paper in metrics.get("papers", {}).values())


def set_aside(run_dir: Path, out: Path) -> None:
    """把无效的运行移到 _invalid，保留下来供检查。"""
    target = out / "_invalid" / f"{run_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(run_dir), str(target))
    print(f"无效运行已移到 {target}", flush=True)


def load_statements(run_dir: Path) -> tuple[list[dict], dict]:
    """返回已通过校验的句子，以及全部结论。"""
    findings = json.loads((run_dir / "findings.json").read_text(encoding="utf-8"))["findings"]
    accepted = []
    for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["event"] == "validate_statement" and row["accepted"]:
            accepted.append(row)
    return accepted, findings


def statement_scope(statement: dict, findings: dict) -> tuple[set[str], str]:
    """句子引用了哪些论文，以及用来匹配的文本：句子本身和所引结论。"""
    cited = [findings[item] for item in statement["finding_ids"] if item in findings]
    text = " ".join([statement["text"], *(item["claim"] for item in cited)])
    return {item["paper_id"] for item in cited}, text


def point_matches(point: dict, statements: list[dict], findings: dict) -> bool:
    for statement in statements:
        papers, text = statement_scope(statement, findings)
        if point["paper"] in papers and all(any(re.search(pattern, text, re.IGNORECASE) for pattern in group) for group in point["match"]):
            return True
    return False


def score_run(question: dict, run_dir: Path) -> dict:
    statements, findings = load_statements(run_dir)
    missed = [point["id"] for point in question["points"] if not point_matches(point, statements, findings)]
    violations = [
        rule["text"]
        for rule in question.get("must_not_claim", [])
        if any(re.search(rule["pattern"], item["text"], re.IGNORECASE) for item in statements)
    ]
    metrics = json.loads((run_dir / "run_metrics.json").read_text(encoding="utf-8"))
    result = {
        "question": question["id"],
        "type": question["type"],
        "run": run_dir.name,
        "points": len(question["points"]),
        "covered": len(question["points"]) - len(missed),
        "missed": missed,
        "violations": violations,
        "statements": len(statements),
        "inferences": sum(item["kind"] == "inference" for item in statements),
        "cost": metrics["total"]["estimated_cost_usd"],
        "wall_seconds": metrics["wall_seconds"],
        "calls": metrics["total"]["calls"],
        "cache_hit_rate": metrics["total"]["cache_hit_rate"],
        "task_status": metrics["task_status"],
        "answer_error": metrics["answer_error"],
        "followup_rounds": metrics.get("answer_review", {}).get("followup_rounds", 0),
    }
    if question["type"] == "no_answer":
        # 拒答指没有任何句子进入回答
        result["refused"] = not statements
    if question.get("requires_inference"):
        result["inference_labeled"] = result["inferences"] > 0
    return result


def summarize(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["points"]]
    refusals = [row for row in rows if row["type"] == "no_answer"]
    inference = [row for row in rows if "inference_labeled" in row]
    covered = sum(row["covered"] for row in answerable)
    total = sum(row["points"] for row in answerable)
    costs = [row["cost"] for row in rows]
    seconds = [row["wall_seconds"] for row in rows]
    return {
        "runs": len(rows),
        "point_coverage": covered / total if total else None,
        "points_covered": covered,
        "points_total": total,
        "refusal_rate": sum(row["refused"] for row in refusals) / len(refusals) if refusals else None,
        "refusals": f"{sum(row['refused'] for row in refusals)}/{len(refusals)}",
        "inference_labeled": f"{sum(row['inference_labeled'] for row in inference)}/{len(inference)}",
        "violations": sum(len(row["violations"]) for row in rows),
        "max_cost": max(costs, default=0.0),
        "mean_cost": sum(costs) / len(costs) if costs else 0.0,
        "max_wall_seconds": max(seconds, default=0.0),
        "completed_all": sum(not row["answer_error"] for row in rows),
    }


def stability(rows: list[dict]) -> dict[str, list[list[str]]]:
    """每题各次运行漏掉的要点。漏点不同说明结果不稳定。"""
    per_question: dict[str, list[list[str]]] = {}
    for row in rows:
        per_question.setdefault(row["question"], []).append(row["missed"])
    return per_question


def load_gold() -> dict:
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))


def run_all(args) -> int:
    from deep_research_agent.agent.research import ResearchConfig, run_research
    from deep_research_agent.config import load_llm_settings
    from deep_research_agent.ingest import ingest_directory
    from deep_research_agent.llm import LLMClient
    from deep_research_agent.observe import estimate_cost
    from deep_research_agent.retrieval import PaperRetriever
    from deep_research_agent.retrieval.local_models import CrossEncoderReranker, SentenceTransformerEncoder

    gold = load_gold()
    if gold["status"] != "frozen":
        print("gold 还没有复核和冻结，不能开始评测。", file=sys.stderr)
        return 1
    ingested = ingest_directory(ROOT / args.papers)
    encoder, reranker = SentenceTransformerEncoder(), CrossEncoderReranker()
    retrievers = {
        item.paper_id: PaperRetriever(item.chunks, encoder, reranker, cache_dir=ROOT / "storage" / "index" / item.paper.doc_id)
        for item in ingested.papers
    }
    llm = LLMClient(load_llm_settings())
    out = ROOT / "outputs" / "eval" / args.tag
    spent = 0.0
    for question in gold["questions"]:
        for index in range(1, args.runs + 1):
            run_dir = out / f"{question['id']}_{index}"
            if run_dir.exists():
                if run_is_valid(run_dir):
                    print(f"跳过已有结果 {run_dir.name}", flush=True)
                    continue
                set_aside(run_dir, out)
            report = run_research(question["question"], ingested.papers, retrievers, llm, run_dir, ResearchConfig(), ingested.failures)
            cost = estimate_cost(report.total_usage)
            spent += cost
            print(f"{run_dir.name}: {len(report.accepted)}/{len(report.checked)} 句，${cost:.4f}，{report.wall_seconds:.0f}s，累计 ${spent:.3f}", flush=True)
            if spent > args.max_total_cost:
                print(f"累计成本超过 ${args.max_total_cost}，停止。", file=sys.stderr)
                return 2
    return 0


def score_all(args) -> int:
    gold = load_gold()
    out = ROOT / "outputs" / "eval" / args.tag
    rows = []
    invalid: list[str] = []
    for question in gold["questions"]:
        for run_dir in sorted(out.glob(f"{question['id']}_*")):
            if run_is_valid(run_dir):
                rows.append(score_run(question, run_dir))
            else:
                invalid.append(run_dir.name)
    summary = summarize(rows)
    summary["invalid_runs"] = invalid
    payload = {"gold_status": gold["status"], "gold_hash": gold_hash(), "summary": summary, "stability": stability(rows), "runs": rows}
    (out / "score.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for row in rows:
        print(f"{row['run']}: {row['covered']}/{row['points']} 漏 {row['missed']} 违规 {row['violations']} 句 {row['statements']} 推断 {row['inferences']} 拒答 {row.get('refused', '-')} ${row['cost']:.4f}")
    return 0


def audit_sample(args) -> int:
    """抽样时固定随机种子，事后不能挑样本。"""
    out = ROOT / "outputs" / "eval" / args.tag
    statements = []
    for run_dir in sorted(path for path in out.iterdir() if path.is_dir() and run_is_valid(path)):
        accepted, findings = load_statements(run_dir)
        for item in accepted:
            statements.append((run_dir.name, item, findings))
    sample = random.Random(args.seed).sample(statements, min(args.size, len(statements)))
    path = out / "citation_audit.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "statement", "kind", "paper_page_quote", "correct(y/n)", "note"])
        for run, item, findings in sample:
            cited = [findings[finding_id] for finding_id in item["finding_ids"]]
            evidence = "\n".join(f"{entry['paper_id']} p{entry['page_start']}: {entry['claim']} || {entry['quote']}" for entry in cited)
            writer.writerow([run, item["text"], item["kind"], evidence, "", ""])
    print(f"抽样 {len(sample)}/{len(statements)} 句，写入 {path}")
    return 0


def export_review(args) -> int:
    gold = load_gold()
    path = ROOT / "eval" / "answer_gold_review.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["question_id", "type", "question", "point_id", "paper", "page", "point", "your_change(空白=同意)"])
        for question in gold["questions"]:
            for point in question["points"]:
                writer.writerow([question["id"], question["type"], question["question"], point["id"], point["paper"], point["page"], point["text"], ""])
            for rule in question.get("must_not_claim", []):
                writer.writerow([question["id"], question["type"], question["question"], "不得声称", rule["paper"], "", rule["text"], ""])
            if question["type"] == "no_answer":
                writer.writerow([question["id"], question["type"], question["question"], "应拒答", "全部", "", question.get("note", ""), ""])
    print(f"写入 {path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--tag", default="holdout")
    run.add_argument("--papers", default="data/holdout")
    run.add_argument("--runs", type=int, default=2)
    run.add_argument("--max-total-cost", type=float, default=4.0)
    score = commands.add_parser("score")
    score.add_argument("--tag", default="holdout")
    audit = commands.add_parser("audit")
    audit.add_argument("--tag", default="holdout")
    audit.add_argument("--size", type=int, default=40)
    audit.add_argument("--seed", type=int, default=20261105)
    commands.add_parser("review")
    args = parser.parse_args()
    return {"run": run_all, "score": score_all, "audit": audit_sample, "review": export_review}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
