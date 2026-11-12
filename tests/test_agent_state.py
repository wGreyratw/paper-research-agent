import pytest

from deep_research_agent.agent.models import Finding, NotFoundRecord, TaskStatus, Verdict, VerdictStatus
from deep_research_agent.agent.state import active_findings, add_usage, derive_task_status, merge_by_id, revision_count
from deep_research_agent.llm.client import Usage

TASK = "paper_001.sq_1"


def finding(finding_id, supersedes=None, task=TASK):
    return Finding(
        finding_id=finding_id,
        task_id=task,
        paper_id="paper_001",
        claim="c",
        quote="q",
        chunk_ids=["x"],
        page_start=1,
        page_end=1,
        supersedes=supersedes,
    )


def verdict(finding_id, status):
    return Verdict(finding_id=finding_id, status=status, reason="r", layer="llm_judge")


def status_of(findings=(), verdicts=(), not_found=False, **kwargs):
    return derive_task_status(
        TASK,
        {item.finding_id: item for item in findings},
        {item.finding_id: item for item in verdicts},
        {TASK: NotFoundRecord(task_id=TASK, reason="r")} if not_found else {},
        **kwargs,
    )


S, P, U, N = VerdictStatus.SUPPORTED, VerdictStatus.PARTIAL, VerdictStatus.UNSUPPORTED, VerdictStatus.NOT_LLM_VERIFIED


def test_pending_without_records():
    assert status_of() == TaskStatus.PENDING


def test_saved_without_verdict_is_in_review():
    assert status_of([finding("a")]) == TaskStatus.IN_REVIEW


def test_supported_is_completed():
    assert status_of([finding("a")], [verdict("a", S)]) == TaskStatus.COMPLETED


@pytest.mark.parametrize("status", [P, U])
def test_failed_finding_stays_in_review_while_revisions_remain(status):
    assert status_of([finding("a")], [verdict("a", status)]) == TaskStatus.IN_REVIEW


def test_supported_plus_fixable_finding_is_not_completed():
    assert status_of([finding("a"), finding("b")], [verdict("a", S), verdict("b", P)]) == TaskStatus.IN_REVIEW


def test_revisions_exhausted_without_support_needs_review():
    chain = [finding("a"), finding("b", "a"), finding("c", "b")]
    assert status_of(chain, [verdict("c", U)], max_revisions=2) == TaskStatus.NEEDS_REVIEW


def test_revisions_exhausted_with_support_is_completed():
    chain = [finding("s"), finding("a"), finding("b", "a"), finding("c", "b")]
    assert status_of(chain, [verdict("s", S), verdict("c", U)], max_revisions=2) == TaskStatus.COMPLETED


def test_superseded_failure_no_longer_counts():
    assert status_of([finding("a"), finding("b", "a")], [verdict("a", U), verdict("b", S)]) == TaskStatus.COMPLETED


def test_judge_unavailable_needs_review_without_revision_loop():
    assert status_of([finding("a")], [verdict("a", N)]) == TaskStatus.NEEDS_REVIEW


def test_not_found_is_terminal():
    assert status_of(not_found=True) == TaskStatus.NOT_FOUND
    assert status_of([finding("a")], [verdict("a", U)], not_found=True) == TaskStatus.NOT_FOUND


def test_supported_beats_not_found():
    assert status_of([finding("a")], [verdict("a", S)], not_found=True) == TaskStatus.COMPLETED


def test_exhausted_turns_open_tasks_incomplete():
    assert status_of(exhausted=True) == TaskStatus.INCOMPLETE
    assert status_of([finding("a")], exhausted=True) == TaskStatus.INCOMPLETE
    assert status_of([finding("a")], [verdict("a", S)], exhausted=True) == TaskStatus.COMPLETED


def test_active_and_revision_helpers():
    findings = {item.finding_id: item for item in [finding("a"), finding("b", "a"), finding("z", task="other")]}
    assert {item.finding_id for item in active_findings(findings)} == {"b", "z"}
    assert [item.finding_id for item in active_findings(findings, TASK)] == ["b"]
    assert revision_count(findings, TASK) == 1


def test_reducers():
    assert merge_by_id({"a": 1}, {"b": 2, "a": 3}) == {"a": 3, "b": 2}
    assert merge_by_id(None, {"a": 1}) == {"a": 1}
    assert add_usage(None, Usage(calls=1)).calls == 1
    assert add_usage(Usage(calls=2), Usage(calls=3)).calls == 5
