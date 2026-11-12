"""单篇论文的 Agent 循环：llm → tools → llm ... → gate。

llm 节点只代表一次模型调用；Agent 指整个循环。
模型决定下一步做什么，代码决定能否继续和能否结束。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, StateGraph

from ..ingest.models import Chunk
from ..llm.client import RETRYABLE_ERRORS, LLMClient, Usage
from ..observe.cost import estimate_cost
from ..observe.trace import TraceWriter
from ..retrieval.retriever import PaperRetriever
from ..tools.paper_tools import ToolConfig, make_tool_node, make_tools
from ..verify.judge import Judge
from .messages import response_to_message, to_openai_messages
from .models import Finding, NotFoundRecord, SearchRecord, Task, TaskStatus, Verdict, VerdictStatus
from .prompts import SYSTEM_PROMPT, render_status_note, render_tasks_message
from .review import Reviewer, ReviewGap, ReviewUnavailable, render_gaps_message
from .state import PaperAgentState, active_findings, derive_task_status


@dataclass(frozen=True)
class LoopConfig:
    """根据阶段 5、6 实测设定：单篇 5 到 6 个任务时最高 33 轮、$0.0641。"""

    max_turns: int = 50
    max_cost_usd: float = 0.15
    """按成本而不是累计 token 限制：每轮重发历史会让 token 快速累加，但大部分命中便宜的缓存。"""
    max_repeated_calls: int = 3
    max_reviews: int = 2
    thinking: bool = False
    tools: ToolConfig = field(default_factory=ToolConfig)


@dataclass(frozen=True)
class PaperRunResult:
    paper_id: str
    findings: dict[str, Finding]
    verdicts: dict[str, Verdict]
    not_found: dict[str, NotFoundRecord]
    searches: list[SearchRecord]
    task_status: dict[str, TaskStatus]
    usage: Usage
    turns: int
    stop_reason: str | None
    reviews: int = 0
    reviews_skipped: int = 0
    gate_rejections: int = 0
    unresolved_gaps: list[ReviewGap] = field(default_factory=list)
    """最后一次审查报告、循环结束时仍未解决的缺口。写入待复核清单。"""


def open_items(state: PaperAgentState, tasks: list[Task], max_revisions: int) -> list[str]:
    """门禁和状态提示共用：列出结构上还没有处理完的任务及原因。"""
    findings = state.get("findings", {})
    verdicts = state.get("verdicts", {})
    not_found = state.get("not_found", {})
    items: list[str] = []
    for task in tasks:
        status = derive_task_status(task.task_id, findings, verdicts, not_found, max_revisions)
        if status == TaskStatus.PENDING:
            items.append(f"{task.task_id} has no finding yet")
        elif status == TaskStatus.IN_REVIEW:
            unverified = [item.finding_id for item in active_findings(findings, task.task_id) if item.finding_id not in verdicts]
            failed = [
                item.finding_id
                for item in active_findings(findings, task.task_id)
                if item.finding_id in verdicts and verdicts[item.finding_id].status.value in ("partial", "unsupported")
            ]
            if unverified:
                items.append(f"{task.task_id} has unverified findings {unverified}")
            if failed:
                items.append(f"{task.task_id} has findings to correct {failed}")
    return items


def pending_gaps(state: PaperAgentState) -> list[ReviewGap]:
    """最近一次审查的缺口中，还没有被审查之后的新结论解决的部分。

    一个 chunk 可能包含多个事实，所以审查前就引用过它的结论不算解决。
    新结论必须属于同一任务、引用缺口的原文，并且通过核验。
    """
    verdicts = state.get("verdicts", {})
    before = set(state.get("findings_at_review", []))
    resolved = {
        (finding.task_id, chunk_id)
        for finding in active_findings(state.get("findings", {}))
        if finding.finding_id not in before
        and finding.finding_id in verdicts
        and verdicts[finding.finding_id].status == VerdictStatus.SUPPORTED
        for chunk_id in finding.chunk_ids
    }
    return [
        gap for gap in state.get("review_gaps", []) if not any((gap.task_id, chunk_id) in resolved for chunk_id in gap.chunk_ids)
    ]


def _call_signature(tool_calls: list[dict[str, Any]]) -> str:
    return json.dumps([[call["name"], call["args"]] for call in tool_calls], sort_keys=True, ensure_ascii=False)


def build_paper_graph(
    tasks: list[Task],
    tools: list,
    llm: LLMClient,
    config: LoopConfig,
    trace: TraceWriter | None = None,
    paper_id: str | None = None,
    reviewer: Reviewer | None = None,
):
    schemas = [convert_to_openai_tool(item) for item in tools]
    system = SystemMessage(SYSTEM_PROMPT)
    max_revisions = config.tools.max_revisions

    def over_limit(state: PaperAgentState) -> str | None:
        if state.get("turn_count", 0) >= config.max_turns:
            return "turn_limit"
        if estimate_cost(state.get("usage") or Usage()) >= config.max_cost_usd:
            return "cost_limit"
        return None

    def llm_node(state: PaperAgentState) -> dict[str, Any]:
        turn = state.get("turn_count", 0) + 1
        gaps = [f"{gap.task_id} ({', '.join(gap.chunk_ids)})" for gap in pending_gaps(state)]
        note = render_status_note(open_items(state, tasks, max_revisions), config.max_turns - turn + 1, gaps)
        request = to_openai_messages([system, *state["messages"]]) + [{"role": "user", "content": note}]
        try:
            response = llm.chat(request, tools=schemas, thinking=config.thinking)
        except RETRYABLE_ERRORS as error:
            # 已重试多次仍失败：保留进度并结束。认证和参数错误会直接抛出
            if trace:
                trace.record("llm_error", paper_id=paper_id, turn=turn, error=f"{type(error).__name__}: {error}")
            return {"stop_reason": f"llm_error: {type(error).__name__}"}

        message = response_to_message(response)
        if trace:
            trace.record(
                "llm",
                paper_id=paper_id,
                turn=turn,
                model=response.model,
                finish_reason=response.finish_reason,
                content=response.content,
                reasoning_chars=len(response.reasoning_content or ""),
                tool_calls=[{"name": call["name"], "args": call["args"]} for call in message.tool_calls],
                usage=response.usage,
            )
        update: dict[str, Any] = {"messages": [message], "turn_count": turn, "usage": response.usage}

        signature = _call_signature(message.tool_calls) if message.tool_calls else None
        repeats = state.get("repeat_count", 0) + 1 if signature and signature == state.get("last_call_signature") else 0
        update["last_call_signature"] = signature
        update["repeat_count"] = repeats
        if repeats >= config.max_repeated_calls:
            update["stop_reason"] = "repeated_calls"
        return update

    def gate_node(state: PaperAgentState) -> dict[str, Any]:
        """只检查结构。任务是否答全由后面的审查判断。"""
        if state.get("stop_reason"):
            return {}
        missing = open_items(state, tasks, max_revisions)
        limit = over_limit(state)
        if trace:
            trace.record("gate", paper_id=paper_id, turn=state.get("turn_count", 0), missing=missing, limit=limit)
        if not missing:
            # 超限时没有预算再查，审查发现缺口也无法处理，所以不再审查
            if reviewer is None or limit or state.get("review_count", 0) >= config.max_reviews:
                return {"gate_passed": True, "stop_reason": "completed"}
            return {"gate_passed": True}
        if limit:
            return {"stop_reason": limit}
        note = "Cannot finish yet. Open items: " + "; ".join(missing) + ". Continue using the tools."
        return {"messages": [HumanMessage(note)], "gate_rejections": state.get("gate_rejections", 0) + 1}

    def review_node(state: PaperAgentState) -> dict[str, Any]:
        count = state.get("review_count", 0) + 1
        try:
            result = reviewer.review(
                tasks,
                state.get("findings", {}),
                state.get("verdicts", {}),
                state.get("not_found", {}),
                state.get("searches", []),
            )
        except ReviewUnavailable as error:
            if trace:
                trace.record("review_error", paper_id=paper_id, review=count, error=str(error))
            return {"review_count": count, "reviews_skipped": state.get("reviews_skipped", 0) + 1, "stop_reason": "completed"}

        if trace:
            trace.record("review", paper_id=paper_id, review=count, gaps=result.gaps, discarded=result.discarded, usage=result.usage)
        update: dict[str, Any] = {
            "review_count": count,
            "usage": result.usage,
            "review_gaps": result.gaps,
            "findings_at_review": list(state.get("findings", {})),
        }
        if result.gaps:
            update["messages"] = [HumanMessage(render_gaps_message(result.gaps))]
            update["gate_passed"] = False
        else:
            update["stop_reason"] = "completed"
        return update

    def route_after_llm(state: PaperAgentState) -> str:
        if state.get("stop_reason"):
            return "gate"
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else "gate"

    def route_after_tools(state: PaperAgentState) -> str:
        return "gate" if over_limit(state) else "llm"

    def route_after_gate(state: PaperAgentState) -> str:
        if state.get("stop_reason"):
            return END
        return "review" if state.get("gate_passed") else "llm"

    def route_after_review(state: PaperAgentState) -> str:
        return END if state.get("stop_reason") else "llm"

    graph = StateGraph(PaperAgentState)
    graph.add_node("llm", llm_node)
    graph.add_node("tools", make_tool_node(tools, trace, paper_id))
    graph.add_node("gate", gate_node)
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", route_after_llm, {"tools": "tools", "gate": "gate"})
    graph.add_conditional_edges("tools", route_after_tools, {"llm": "llm", "gate": "gate"})
    gate_targets = {"llm": "llm", END: END}
    if reviewer is not None:
        gate_targets["review"] = "review"
        graph.add_node("review", review_node)
        graph.add_conditional_edges("review", route_after_review, {"llm": "llm", END: END})
    graph.add_conditional_edges("gate", route_after_gate, gate_targets)
    return graph.compile()


def run_paper_agent(
    paper_id: str,
    paper_title: str,
    tasks: list[Task],
    chunks: list[Chunk],
    retriever: PaperRetriever,
    llm: LLMClient,
    judge: Judge,
    config: LoopConfig | None = None,
    trace: TraceWriter | None = None,
    reviewer: Reviewer | None = None,
) -> PaperRunResult:
    config = config or LoopConfig()
    tools = make_tools(paper_id, tasks, chunks, retriever, judge, config.tools)
    app = build_paper_graph(tasks, tools, llm, config, trace, paper_id, reviewer)
    state = app.invoke(
        {
            "paper_id": paper_id,
            "tasks": tasks,
            "messages": [HumanMessage(render_tasks_message(paper_title, tasks))],
        },
        # 每轮最多经过 llm、tools、gate 三个节点；门禁退回也会多走几步
        {"recursion_limit": 4 * config.max_turns + 20},
    )
    findings = state.get("findings", {})
    verdicts = state.get("verdicts", {})
    not_found = state.get("not_found", {})
    stop_reason = state.get("stop_reason")
    exhausted = stop_reason != "completed"
    return PaperRunResult(
        paper_id=paper_id,
        findings=findings,
        verdicts=verdicts,
        not_found=not_found,
        searches=state.get("searches", []),
        task_status={
            task.task_id: derive_task_status(
                task.task_id, findings, verdicts, not_found, config.tools.max_revisions, exhausted=exhausted
            )
            for task in tasks
        },
        usage=state.get("usage") or Usage(),
        turns=state.get("turn_count", 0),
        stop_reason=stop_reason,
        reviews=state.get("review_count", 0),
        reviews_skipped=state.get("reviews_skipped", 0),
        gate_rejections=state.get("gate_rejections", 0),
        unresolved_gaps=pending_gaps(state),
    )
