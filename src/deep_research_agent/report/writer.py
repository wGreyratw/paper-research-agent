"""写出回答和各类报告。这里不调用模型：引用、页码和统计都由代码生成。

结论和引用保留英文，方便对照原文；回答和报告说明使用中文。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..llm.client import Usage
from ..observe.cost import estimate_cost
from ..observe.trace import to_jsonable

if TYPE_CHECKING:
    from ..agent.graph import PaperRunResult
    from ..agent.models import Finding, Task
    from ..agent.plan import SubQuestion
    from ..synthesis.merge import MergedFindings
    from ..synthesis.validate import CheckedStatement

NO_ANSWER = "这批论文无法回答该问题：查询后没有找到相关内容，或相关结论都没有通过核验。"
NO_RELEVANT_ANSWER = "这批论文无法回答该问题：找到的内容都与问题的条件不符，已从回答中移除。"
RUN_INCOMPLETE = "本次运行没有完成，得不到回答。这不代表论文里没有答案。"


@dataclass(frozen=True)
class RunReport:
    question: str
    papers: dict[str, str]
    sub_questions: list["SubQuestion"]
    tasks: list["Task"]
    results: dict[str, "PaperRunResult"]
    merged: "MergedFindings"
    checked: list["CheckedStatement"] = field(default_factory=list)
    answer_error: str | None = None
    phase_usage: dict[str, Usage] = field(default_factory=dict)
    wall_seconds: float = 0.0
    ingest_failures: dict[str, str] = field(default_factory=dict)
    use_review: bool = True
    followup_rounds: int = 0
    answer_reviews: int = 0
    answer_reviews_skipped: int = 0
    answer_check_skipped: bool = False

    @property
    def accepted(self) -> list["CheckedStatement"]:
        return [item for item in self.checked if item.accepted]

    @property
    def total_usage(self) -> Usage:
        usage = Usage()
        for item in self.phase_usage.values():
            usage += item
        for result in self.results.values():
            usage += result.usage
        return usage


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, default=to_jsonable), encoding="utf-8")


def config_snapshot(out: Path, question: str, config: Any, llm: Any) -> None:
    """保存配置和提示词哈希，用来判断两次运行的结果是否可比。"""
    from ..agent import plan, prompts, review
    from ..synthesis import answer, answer_review, validate
    from ..verify import judge

    sources = {
        "agent": prompts.SYSTEM_PROMPT,
        "plan": plan.SYSTEM_PROMPT,
        "review": review.SYSTEM_PROMPT,
        "judge": judge.SYSTEM_PROMPT,
        "synthesize": answer.SYSTEM_PROMPT,
        "review_answer": answer_review.SYSTEM_PROMPT,
        "validate": validate.SYSTEM_PROMPT,
        "check_answer": validate.ANSWER_CHECK_PROMPT,
        "repair": validate.REPAIR_PROMPT,
    }
    settings = getattr(llm, "settings", None)
    _write_json(
        out / "config_snapshot.json",
        {
            "question": question,
            "model": getattr(settings, "model", None),
            "config": asdict(config) if is_dataclass(config) else str(config),
            "prompt_hashes": {name: hashlib.sha256(text.encode("utf-8")).hexdigest()[:12] for name, text in sources.items()},
        },
    )


def write_plan(out: Path, question: str, sub_questions: list["SubQuestion"], tasks: list["Task"]) -> None:
    _write_json(out / "plan.json", {"question": question, "sub_questions": sub_questions, "tasks": tasks})


def write_paper_result(out: Path, result: "PaperRunResult") -> None:
    """每篇完成后立刻写入，后面的步骤失败时也不丢失这篇的结果。"""
    _write_json(out / "papers" / result.paper_id / "result.json", asdict(result))


def _pages(finding: "Finding") -> str:
    if finding.page_start == finding.page_end:
        return f"第 {finding.page_start} 页"
    return f"第 {finding.page_start}–{finding.page_end} 页"


def _citation(finding_ids: list[str], findings: dict[str, "Finding"]) -> str:
    parts = [f"{findings[item].paper_id} {_pages(findings[item])} `{item}`" for item in dict.fromkeys(finding_ids)]
    return "[" + "；".join(parts) + "]"


def render_answer(report: RunReport) -> str:
    findings = {item.finding_id: item for item in report.merged.supported}
    lines = ["# 回答", "", f"**研究问题：** {report.question}", ""]
    if report.answer_error:
        lines += [f"> **回答未生成或不完整：** {report.answer_error}。各论文的结论见 `evidence_report.md`。", ""]
    elif not report.accepted:
        # 任务没跑完时，没有结论不等于论文里没有答案
        unfinished = any(status.value in ("incomplete", "pending", "in_review") for status in report.merged.task_status.values())
        if unfinished:
            lines += [RUN_INCOMPLETE, ""]
        else:
            lines += [NO_RELEVANT_ANSWER if report.merged.supported else NO_ANSWER, ""]

    known = {item.id for item in report.sub_questions}
    groups = [(item.id, item.text) for item in report.sub_questions]
    if any(item.statement.sub_question_id not in known for item in report.accepted):
        groups.append((None, "其他"))
    for sub_question_id, text in groups:
        members = [
            item
            for item in report.accepted
            if item.statement.sub_question_id == sub_question_id or (sub_question_id is None and item.statement.sub_question_id not in known)
        ]
        if not members:
            continue
        lines += [f"## {text}", ""]
        for kind, label in (("fact", None), ("inference", "**推断：**")):
            selected = [item.statement for item in members if item.statement.kind == kind]
            if selected and label:
                lines += [label, ""]
            lines += [f"- {item.text} {_citation(item.finding_ids, findings)}" for item in selected]
            if selected:
                lines.append("")

    lines += _coverage_notes(report)
    return "\n".join(lines).rstrip() + "\n"


def unused_findings(report: RunReport) -> list["Finding"]:
    used = {item for checked in report.accepted for item in checked.statement.finding_ids}
    return [item for item in report.merged.supported if item.finding_id not in used]


def _coverage_notes(report: RunReport) -> list[str]:
    """把没查到和没做完的情况写在回答里。否则读者会把没提到理解成论文没有。"""
    questions = {task.task_id: task.question for task in report.tasks}
    lines: list[str] = []
    if report.merged.not_found:
        lines += ["## 未找到", ""]
        lines += [f"- `{item.task_id}`：{questions.get(item.task_id, '')}（查询后未找到）" for item in report.merged.not_found]
        lines.append("")

    unfinished = [task_id for task_id, status in report.merged.task_status.items() if status.value in ("incomplete", "needs_review", "pending", "in_review")]
    off_topic = sum(item.off_topic for item in report.checked)
    removed = len(report.checked) - len(report.accepted) - off_topic
    notes = []
    unused = unused_findings(report)
    if report.accepted and unused:
        notes.append(f"{len(unused)} 条已核验结论没有写进回答，可在 `evidence_report.md` 中查看")
    if unfinished:
        notes.append(f"{len(unfinished)} 项任务没有得到已核验的答案：{', '.join(sorted(unfinished))}")
    if report.merged.rejected:
        notes.append(f"{len(report.merged.rejected)} 条结论未通过核验，没有用于回答")
    if removed:
        notes.append(f"{removed} 句回答未通过校验，已移除")
    if off_topic:
        notes.append(f"{off_topic} 句回答与问题不符，已移除")
    repaired = sum(item.accepted and item.original is not None for item in report.checked)
    if repaired:
        notes.append(f"{repaired} 句推断改写后才通过校验，可对照原文")
    if report.merged.unresolved_gaps:
        notes.append(f"{len(report.merged.unresolved_gaps)} 个审查缺口未解决")
    if not report.use_review:
        notes.append("本次运行未做覆盖度审查")
    skipped = sum(result.reviews_skipped for result in report.results.values())
    if skipped:
        notes.append(f"{skipped} 次审查因模型不可用而跳过")
    if report.answer_reviews_skipped:
        notes.append("回答覆盖度审查因模型不可用而跳过")
    if report.answer_check_skipped:
        notes.append("回答整体检查因模型不可用而跳过，这些句子只通过了逐句校验")
    if report.ingest_failures:
        notes.append(f"{len(report.ingest_failures)} 篇论文解析失败，未参与回答：{', '.join(sorted(report.ingest_failures))}")
    if notes:
        lines += ["## 待复核", ""] + [f"- {item}" for item in notes] + ["", "详情见 `needs_review.md`。", ""]
    return lines


def render_evidence(report: RunReport) -> str:
    lines = ["# 证据报告", ""]
    verified = report.merged.supported
    for paper_id, title in report.papers.items():
        lines += [f"## {paper_id}：{title}", ""]
        for task in (item for item in report.tasks if item.paper_id == paper_id):
            status = report.merged.task_status.get(task.task_id)
            lines += [f"### {task.question}", "", f"状态：`{status.value if status else '未知'}`", ""]
            for finding in (item for item in verified if item.task_id == task.task_id):
                lines += [
                    f"- **{finding.claim}**",
                    f"  - 原文：“{finding.quote}”",
                    f"  - 位置：{_pages(finding)}，{', '.join(finding.chunk_ids)}，`{finding.finding_id}`",
                ]
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_needs_review(report: RunReport) -> str:
    lines = ["# 待复核", ""]
    empty = True

    def section(title: str, entries: list[str]) -> None:
        nonlocal empty
        if entries:
            empty = False
            lines.extend([f"## {title}", "", *entries, ""])

    section(
        "未通过校验的回答句子",
        [f"- ({item.layer}) {item.statement.text}\n  - 原因：{item.reason}" for item in report.checked if not item.accepted],
    )
    section(
        "改写后通过校验的推断",
        [f"- {item.statement.text}\n  - 改写前：{item.original}" for item in report.accepted if item.original is not None],
    )
    section(
        "未通过核验的结论",
        [
            f"- `{finding.finding_id}` ({verdict.status.value if verdict else '未核验'}) {finding.claim}\n"
            f"  - 原文：“{finding.quote}”\n  - 原因：{verdict.reason if verdict else '循环结束时尚未核验'}"
            for finding, verdict in report.merged.rejected
        ],
    )
    section(
        "没有得到已核验答案的任务",
        [
            f"- `{task_id}`：`{status.value}`"
            for task_id, status in sorted(report.merged.task_status.items())
            if status.value in ("incomplete", "needs_review", "pending", "in_review")
        ],
    )
    section("未找到的任务", [f"- `{item.task_id}`：{item.reason}" for item in report.merged.not_found])
    section("未解决的审查缺口", [f"- `{gap.task_id}`：{gap.missing}（{', '.join(gap.chunk_ids)}）" for gap in report.merged.unresolved_gaps])
    section(
        "提前结束的论文",
        [f"- `{paper_id}`：{result.stop_reason}" for paper_id, result in sorted(report.results.items()) if result.stop_reason != "completed"],
    )
    section("解析失败的论文", [f"- {name}：{reason}" for name, reason in sorted(report.ingest_failures.items())])
    if empty:
        lines += ["没有需要复核的内容。", ""]
    return "\n".join(lines).rstrip() + "\n"


def _usage_summary(usage: Usage) -> dict[str, Any]:
    return {**asdict(usage), "cache_hit_rate": usage.cache_hit_rate, "estimated_cost_usd": round(estimate_cost(usage), 6)}


def build_metrics(report: RunReport) -> dict[str, Any]:
    statuses: dict[str, int] = {}
    for status in report.merged.task_status.values():
        statuses[status.value] = statuses.get(status.value, 0) + 1
    papers_usage = Usage()
    for result in report.results.values():
        papers_usage += result.usage
    layers: dict[str, int] = {}
    for item in report.checked:
        if not item.accepted:
            layers[item.layer] = layers.get(item.layer, 0) + 1
    return {
        "wall_seconds": round(report.wall_seconds, 1),
        "total": _usage_summary(report.total_usage),
        "phases": {
            **{name: _usage_summary(usage) for name, usage in report.phase_usage.items()},
            "paper_loops": _usage_summary(papers_usage),
        },
        "papers": {
            paper_id: {
                "stop_reason": result.stop_reason,
                "turns": result.turns,
                "reviews": result.reviews,
                "reviews_skipped": result.reviews_skipped,
                "gate_rejections": result.gate_rejections,
                "unresolved_gaps": len(result.unresolved_gaps),
                "estimated_cost_usd": round(estimate_cost(result.usage), 6),
            }
            for paper_id, result in sorted(report.results.items())
        },
        "task_status": statuses,
        "findings": {
            "supported": len(report.merged.supported),
            "rejected": len(report.merged.rejected),
            "unused_in_answer": len(unused_findings(report)),
        },
        "statements": {"total": len(report.checked), "accepted": len(report.accepted), "removed_by_layer": layers},
        "answer_review": {
            "reviews": report.answer_reviews,
            "skipped": report.answer_reviews_skipped,
            "followup_rounds": report.followup_rounds,
            "followup_tasks": sum(1 for task in report.tasks if ".f" in task.task_id.split(".", 1)[-1]),
        },
        "repaired_statements": sum(item.accepted and item.original is not None for item in report.checked),
        "answer_check_skipped": report.answer_check_skipped,
        "answer_error": report.answer_error,
    }


def write_reports(out: Path, report: RunReport) -> None:
    (out / "answer.md").write_text(render_answer(report), encoding="utf-8")
    (out / "evidence_report.md").write_text(render_evidence(report), encoding="utf-8")
    (out / "needs_review.md").write_text(render_needs_review(report), encoding="utf-8")
    verdicts = {key: value for result in report.results.values() for key, value in result.verdicts.items()}
    _write_json(
        out / "findings.json",
        {
            "findings": {key: value for result in report.results.values() for key, value in result.findings.items()},
            "verdicts": verdicts,
            "used_in_answer": sorted({item for checked in report.accepted for item in checked.statement.finding_ids}),
        },
    )
    _write_json(out / "run_metrics.json", build_metrics(report))
