"""单篇论文循环的状态。

模型一轮可以调用多个工具，所以可能被并行写入的字段都要有 reducer。
结论会被取代、核验结果会更新，只追加的 operator.add 不够用，因此按 ID 合并。
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from ..llm.client import Usage
from .models import Finding, NotFoundRecord, SearchRecord, Task, TaskStatus, Verdict, VerdictStatus


def merge_by_id(old: dict, new: dict) -> dict:
    return {**(old or {}), **(new or {})}


def add_usage(old: Usage | None, new: Usage | None) -> Usage:
    return (old or Usage()) + (new or Usage())


class PaperAgentState(TypedDict, total=False):
    paper_id: str
    tasks: list[Task]
    messages: Annotated[list[AnyMessage], add_messages]
    findings: Annotated[dict[str, Finding], merge_by_id]
    verdicts: Annotated[dict[str, Verdict], merge_by_id]
    not_found: Annotated[dict[str, NotFoundRecord], merge_by_id]
    searches: Annotated[list[SearchRecord], operator.add]
    usage: Annotated[Usage, add_usage]
    turn_count: int
    review_count: int
    gate_passed: bool
    gate_rejections: int
    review_gaps: list
    findings_at_review: list[str]
    reviews_skipped: int
    last_call_signature: str | None
    repeat_count: int
    stop_reason: str | None


def active_findings(findings: dict[str, Finding], task_id: str | None = None) -> list[Finding]:
    """没有被新结论取代的结论。"""
    superseded = {finding.supersedes for finding in findings.values() if finding.supersedes}
    return [
        finding
        for finding in findings.values()
        if finding.finding_id not in superseded and (task_id is None or finding.task_id == task_id)
    ]


def revision_count(findings: dict[str, Finding], task_id: str) -> int:
    return sum(1 for finding in findings.values() if finding.task_id == task_id and finding.supersedes)


def derive_task_status(
    task_id: str,
    findings: dict[str, Finding],
    verdicts: dict[str, Verdict],
    not_found: dict[str, NotFoundRecord],
    max_revisions: int = 2,
    exhausted: bool = False,
) -> TaskStatus:
    """exhausted=True 表示循环已超限，未处理完的任务记为 incomplete。"""
    status = _derive(task_id, findings, verdicts, not_found, max_revisions)
    if exhausted and status in (TaskStatus.PENDING, TaskStatus.IN_REVIEW):
        return TaskStatus.INCOMPLETE
    return status


def _derive(task_id, findings, verdicts, not_found, max_revisions) -> TaskStatus:
    active = active_findings(findings, task_id)
    if any(finding.finding_id not in verdicts for finding in active):
        return TaskStatus.IN_REVIEW

    statuses = [verdicts[finding.finding_id].status for finding in active]
    has_supported = VerdictStatus.SUPPORTED in statuses
    # 判定模型不可用时，修改结论也无济于事，所以不算待修改
    needs_fix = any(status in (VerdictStatus.PARTIAL, VerdictStatus.UNSUPPORTED) for status in statuses)
    can_revise = revision_count(findings, task_id) < max_revisions

    if not has_supported and task_id in not_found:
        return TaskStatus.NOT_FOUND
    if needs_fix and can_revise:
        return TaskStatus.IN_REVIEW
    if has_supported:
        return TaskStatus.COMPLETED
    return TaskStatus.NEEDS_REVIEW if active else TaskStatus.PENDING
