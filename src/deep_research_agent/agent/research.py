"""主图：规划 → 按论文并行跑 Agent 循环 → 合并 → 综合 → 回答审查 → 校验 → 报告。

回答审查发现缺口时，给对应论文追加任务，回到单篇循环，再重新合并和综合。
预处理在图外完成：检索器不可序列化，通过闭包传入节点，不放进 State。
每篇循环有自己的 State，彼此隔离，主图只接收精简后的结果。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any, TypedDict

import openai
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from ..ingest.pipeline import IngestedPaper
from ..llm.client import LLMClient, Usage
from ..observe.cost import estimate_cost
from ..observe.trace import TraceWriter
from ..report.writer import RunReport, config_snapshot, write_paper_result, write_plan, write_reports
from ..retrieval.retriever import PaperRetriever
from ..synthesis.answer import Statement, SynthesisUnavailable, Synthesizer
from ..synthesis.answer_review import AnswerReviewer, AnswerReviewUnavailable, make_followup_tasks
from ..synthesis.merge import MergedFindings, merge_results
from ..synthesis.validate import AnswerChecker, AnswerValidator, CheckedStatement, StatementRepairer, withdraw_answer
from ..verify.judge import Judge
from .graph import LoopConfig, PaperRunResult, run_paper_agent
from .models import Task, TaskStatus
from .plan import Planner, SubQuestion, make_tasks
from .review import Reviewer
from .state import merge_by_id

# 可重试的错误已由 LLM 客户端和循环处理。走到这里的状态码错误（认证、参数、余额不足等）
# 说明配置或账户有问题，继续跑其他论文也会失败，所以直接抛出
_FATAL_ERRORS = (openai.APIStatusError,)


@dataclass(frozen=True)
class ResearchConfig:
    loop: LoopConfig = field(default_factory=LoopConfig)
    max_parallel_papers: int = 4
    use_review: bool = True
    max_followup_rounds: int = 2
    """回答审查最多追加几轮任务。0 表示不做回答审查。"""


class ResearchState(TypedDict, total=False):
    question: str
    sub_questions: list[SubQuestion]
    tasks: list[Task]
    pending_tasks: list[Task]
    results: Annotated[dict[str, PaperRunResult], merge_by_id]
    phase_usage: Annotated[dict[str, Usage], merge_by_id]
    merged: MergedFindings
    statements: list[Statement] | None
    checked: list[CheckedStatement]
    answer_error: str | None
    followup_rounds: int
    answer_reviews: int
    answer_reviews_skipped: int
    answer_check_skipped: bool
    supported_at_synthesis: int
    review_done: bool


def combine_results(previous: PaperRunResult, new: PaperRunResult) -> PaperRunResult:
    """把补查结果并入这篇论文原来的结果。"""
    return PaperRunResult(
        paper_id=previous.paper_id,
        findings={**previous.findings, **new.findings},
        verdicts={**previous.verdicts, **new.verdicts},
        not_found={**previous.not_found, **new.not_found},
        searches=[*previous.searches, *new.searches],
        task_status={**previous.task_status, **new.task_status},
        usage=previous.usage + new.usage,
        turns=previous.turns + new.turns,
        # 原任务已经有结果。补查没有跑完不影响它们，但要在报告里看得到
        stop_reason=previous.stop_reason if new.stop_reason == "completed" else new.stop_reason,
        reviews=previous.reviews + new.reviews,
        reviews_skipped=previous.reviews_skipped + new.reviews_skipped,
        gate_rejections=previous.gate_rejections + new.gate_rejections,
        unresolved_gaps=[*previous.unresolved_gaps, *new.unresolved_gaps],
    )


def remaining_loop_config(config: LoopConfig, spent: PaperRunResult) -> LoopConfig:
    """补查和原任务共用单篇的轮数和成本上限。"""
    return replace(
        config,
        max_turns=config.max_turns - spent.turns,
        max_cost_usd=config.max_cost_usd - estimate_cost(spent.usage),
    )


def has_budget(config: LoopConfig, spent: PaperRunResult) -> bool:
    remaining = remaining_loop_config(config, spent)
    return remaining.max_turns > 0 and remaining.max_cost_usd > 0


def build_research_graph(
    papers: list[IngestedPaper],
    retrievers: dict[str, PaperRetriever],
    llm: LLMClient,
    judge: Judge,
    config: ResearchConfig,
    out_dir: Path,
    trace: TraceWriter,
):
    titles = {paper.paper_id: paper.paper.title for paper in papers}
    by_id = {paper.paper_id: paper for paper in papers}
    planner = Planner(llm)
    synthesizer = Synthesizer(llm)
    answer_reviewer = AnswerReviewer(llm)
    validator = AnswerValidator(llm)
    answer_checker = AnswerChecker(llm)
    repairer = StatementRepairer(llm, validator)

    def add_phase(state: ResearchState, name: str, usage: Usage) -> dict[str, Usage]:
        """同一阶段可能运行多次，用量要累加。"""
        return {name: state.get("phase_usage", {}).get(name, Usage()) + usage}

    def plan_node(state: ResearchState) -> dict[str, Any]:
        sub_questions, usage = planner.plan(state["question"], titles)
        tasks = make_tasks(sub_questions, list(titles))
        write_plan(out_dir, state["question"], sub_questions, tasks)
        trace.record("plan", sub_questions=sub_questions, tasks=[task.task_id for task in tasks], usage=usage)
        return {"sub_questions": sub_questions, "tasks": tasks, "pending_tasks": tasks, "phase_usage": {"plan": usage}}

    def dispatch(state: ResearchState) -> list[Send]:
        pending = state.get("pending_tasks", [])
        return [
            Send(
                "paper_loop",
                {
                    "paper_id": paper_id,
                    "tasks": [task for task in pending if task.paper_id == paper_id],
                    "previous": state.get("results", {}).get(paper_id),
                },
            )
            for paper_id in titles
            if any(task.paper_id == paper_id for task in pending)
        ]

    def paper_loop_node(payload: dict[str, Any]) -> dict[str, Any]:
        paper_id, tasks, previous = payload["paper_id"], payload["tasks"], payload.get("previous")
        paper = by_id[paper_id]
        retriever = retrievers[paper_id]
        # 补查任务不再做单篇审查：回答审查会再看一次，而且要控制成本
        reviewer = Reviewer(llm, retriever) if config.use_review and previous is None else None
        loop_config = remaining_loop_config(config.loop, previous) if previous else config.loop
        try:
            result = run_paper_agent(paper_id, titles[paper_id], tasks, paper.chunks, retriever, llm, judge, loop_config, trace, reviewer)
        except _FATAL_ERRORS:
            raise
        except Exception as error:
            # 单篇失败不影响其他论文；这篇的任务记为未完成，写入报告
            trace.record("paper_error", paper_id=paper_id, error=f"{type(error).__name__}: {error}")
            result = PaperRunResult(
                paper_id=paper_id,
                findings={},
                verdicts={},
                not_found={},
                searches=[],
                task_status={task.task_id: TaskStatus.INCOMPLETE for task in tasks},
                usage=Usage(),
                turns=0,
                stop_reason=f"error: {type(error).__name__}",
            )
        if previous:
            result = combine_results(previous, result)
        write_paper_result(out_dir, result)
        return {"results": {paper_id: result}}

    def merge_node(state: ResearchState) -> dict[str, Any]:
        merged = merge_results(list(state.get("results", {}).values()))
        trace.record("merge", supported=len(merged.supported), rejected=len(merged.rejected), not_found=len(merged.not_found))
        return {"merged": merged, "pending_tasks": []}

    def synthesize_node(state: ResearchState) -> dict[str, Any]:
        merged = state["merged"]
        if not merged.supported:
            # 没有已核验结论时不调用模型，由报告说明无法回答
            return {"statements": None, "answer_error": None, "review_done": True}
        if state.get("statements") and len(merged.supported) <= state.get("supported_at_synthesis", 0):
            # 补查没有带来新结论，再综合一次也不会多出内容
            trace.record("synthesize_skipped", reason="no new findings")
            return {"review_done": True}
        try:
            synthesis = synthesizer.synthesize(state["question"], state["sub_questions"], titles, state["tasks"], merged.supported)
        except SynthesisUnavailable as error:
            trace.record("synthesize_error", error=str(error), usage=error.usage)
            update: dict[str, Any] = {"phase_usage": add_phase(state, "synthesize", error.usage), "review_done": True}
            if not state.get("statements"):
                # 补查后的综合失败时，上一版回答仍然可用
                update.update({"statements": None, "answer_error": f"综合回答失败：{error}"})
            return update
        trace.record("synthesize", statements=synthesis.statements, usage=synthesis.usage)
        return {
            "statements": synthesis.statements,
            "answer_error": None,
            "supported_at_synthesis": len(merged.supported),
            "phase_usage": add_phase(state, "synthesize", synthesis.usage),
        }

    def review_answer_node(state: ResearchState) -> dict[str, Any]:
        merged = state["merged"]
        rounds = state.get("followup_rounds", 0)
        if rounds >= config.max_followup_rounds:
            return {"review_done": True}
        count = state.get("answer_reviews", 0) + 1
        try:
            result = answer_reviewer.review(
                state["question"],
                state["sub_questions"],
                titles,
                state["statements"],
                {item.finding_id: item.paper_id for item in merged.supported},
                {item.task_id for item in merged.not_found},
            )
        except AnswerReviewUnavailable as error:
            trace.record("answer_review_error", error=str(error), usage=error.usage)
            return {
                "review_done": True,
                "answer_reviews_skipped": state.get("answer_reviews_skipped", 0) + 1,
                "phase_usage": add_phase(state, "review_answer", error.usage),
            }

        results = state.get("results", {})
        gaps = [gap for gap in result.gaps if has_budget(config.loop, results[gap.paper_id])]
        trace.record(
            "answer_review", review=count, gaps=result.gaps, discarded=result.discarded, over_budget=len(result.gaps) - len(gaps), usage=result.usage
        )
        update: dict[str, Any] = {"answer_reviews": count, "phase_usage": add_phase(state, "review_answer", result.usage)}
        if not gaps:
            return {**update, "review_done": True}
        followups = make_followup_tasks(gaps, rounds + 1)
        return {**update, "tasks": [*state["tasks"], *followups], "pending_tasks": followups, "followup_rounds": rounds + 1}

    def route_after_synthesize(state: ResearchState) -> str:
        return "validate_answer" if state.get("review_done") else "review_answer"

    def route_after_review(state: ResearchState) -> list[Send] | str:
        return "validate_answer" if state.get("review_done") else dispatch(state)

    def validate_answer_node(state: ResearchState) -> dict[str, Any]:
        statements = state.get("statements")
        if not statements:
            return {"checked": []}
        checked, usage = validator.validate(state["question"], statements, state["merged"].supported)
        phases = add_phase(state, "validate", usage)
        cross_paper = {item.id for item in state["sub_questions"] if item.scope == "cross_paper"}
        checked, attempts, repair_usage = repairer.repair(state["question"], checked, state["merged"].supported, cross_paper)
        if attempts:
            phases.update(add_phase(state, "repair", repair_usage))
        for attempt in attempts:
            trace.record("repair_statement", original=attempt.original, rewritten=attempt.rewritten, accepted=attempt.accepted, reason=attempt.reason)
        accepted = [item.statement for item in checked if item.accepted]
        withdrawn = skipped = False
        if accepted:
            result, check_usage = answer_checker.check(state["question"], accepted)
            trace.record("check_answer", answers=result.answers, reason=result.reason, available=result.available, usage=check_usage)
            phases.update(add_phase(state, "check_answer", check_usage))
            skipped = not result.available
            if not result.answers:
                checked = withdraw_answer(checked, result.reason)
                withdrawn = True
        for item in checked:
            trace.record(
                "validate_statement",
                text=item.statement.text,
                kind=item.statement.kind,
                sub_question_id=item.statement.sub_question_id,
                finding_ids=item.statement.finding_ids,
                accepted=item.accepted,
                layer=item.layer,
                reason=item.reason,
                original=item.original,
            )
        # 句子全部不切题，或合起来没有回答问题，都不是运行失败，而是这些论文回答不了这个问题
        answered = withdrawn or any(item.accepted for item in checked) or all(item.off_topic for item in checked)
        error = None if answered else "综合回答的所有句子都没有通过校验"
        return {"checked": checked, "answer_error": error, "answer_check_skipped": skipped, "phase_usage": phases}

    graph = StateGraph(ResearchState)
    graph.add_node("plan", plan_node)
    graph.add_node("paper_loop", paper_loop_node)
    graph.add_node("merge", merge_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("review_answer", review_answer_node)
    graph.add_node("validate_answer", validate_answer_node)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", dispatch, ["paper_loop"])
    graph.add_edge("paper_loop", "merge")
    graph.add_edge("merge", "synthesize")
    graph.add_conditional_edges("synthesize", route_after_synthesize, ["review_answer", "validate_answer"])
    graph.add_conditional_edges("review_answer", route_after_review, ["paper_loop", "validate_answer"])
    graph.add_edge("validate_answer", END)
    return graph.compile()


def run_research(
    question: str,
    papers: list[IngestedPaper],
    retrievers: dict[str, PaperRetriever],
    llm: LLMClient,
    out_dir: str | Path,
    config: ResearchConfig | None = None,
    ingest_failures: dict[str, str] | None = None,
    judge: Judge | None = None,
) -> RunReport:
    """运行一次并写出全部报告。out_dir 已有内容时报错，避免覆盖之前的结果或混入旧轨迹。"""
    config = config or ResearchConfig()
    if not papers:
        raise ValueError("没有可用的论文")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"输出目录不为空：{out}")
    out.mkdir(parents=True, exist_ok=True)
    config_snapshot(out, question, config, llm)

    trace = TraceWriter(out / "trace.jsonl")
    app = build_research_graph(papers, retrievers, llm, judge or Judge(llm), config, out, trace)
    started = time.perf_counter()
    state = app.invoke({"question": question}, {"max_concurrency": config.max_parallel_papers, "recursion_limit": 60})
    write_plan(out, question, state["sub_questions"], state["tasks"])
    report = RunReport(
        question=question,
        papers={paper.paper_id: paper.paper.title for paper in papers},
        sub_questions=state["sub_questions"],
        tasks=state["tasks"],
        results=state.get("results", {}),
        merged=state["merged"],
        checked=state.get("checked", []),
        answer_error=state.get("answer_error"),
        phase_usage=state.get("phase_usage", {}),
        wall_seconds=time.perf_counter() - started,
        ingest_failures=ingest_failures or {},
        use_review=config.use_review,
        followup_rounds=state.get("followup_rounds", 0),
        answer_reviews=state.get("answer_reviews", 0),
        answer_reviews_skipped=state.get("answer_reviews_skipped", 0),
        answer_check_skipped=state.get("answer_check_skipped", False),
    )
    write_reports(out, report)
    return report
