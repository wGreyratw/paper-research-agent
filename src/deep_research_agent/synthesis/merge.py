"""把各篇结果合并成一份，并决定每条结论的去向。只有 supported 的结论能进入回答。"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..agent.graph import PaperRunResult
from ..agent.models import Finding, NotFoundRecord, TaskStatus, Verdict, VerdictStatus
from ..agent.review import ReviewGap
from ..agent.state import active_findings


@dataclass(frozen=True)
class MergedFindings:
    supported: list[Finding] = field(default_factory=list)
    rejected: list[tuple[Finding, Verdict | None]] = field(default_factory=list)
    """没有通过或没有完成核验的结论。写入待复核清单。被取代的结论只保留在轨迹里。"""
    not_found: list[NotFoundRecord] = field(default_factory=list)
    task_status: dict[str, TaskStatus] = field(default_factory=dict)
    unresolved_gaps: list[ReviewGap] = field(default_factory=list)


def merge_results(results: list[PaperRunResult]) -> MergedFindings:
    supported: list[Finding] = []
    rejected: list[tuple[Finding, Verdict | None]] = []
    not_found: list[NotFoundRecord] = []
    task_status: dict[str, TaskStatus] = {}
    gaps: list[ReviewGap] = []
    for result in sorted(results, key=lambda item: item.paper_id):
        for finding in active_findings(result.findings):
            verdict = result.verdicts.get(finding.finding_id)
            if verdict and verdict.status == VerdictStatus.SUPPORTED:
                supported.append(finding)
            else:
                rejected.append((finding, verdict))
        # 同一任务同时有已通过结论和未找到记录时，以结论为准
        not_found.extend(
            record for task_id, record in result.not_found.items() if result.task_status.get(task_id) == TaskStatus.NOT_FOUND
        )
        task_status.update(result.task_status)
        gaps.extend(result.unresolved_gaps)
    return MergedFindings(supported, rejected, not_found, task_status, gaps)
