"""五个工具。工具只判断单次操作是否合法，能否结束由门禁决定。

可预期的拒绝（如引用不存在）作为正常结果返回，模型可以据此修正。
工具说明面向模型，所以用英文。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, ToolRuntime
from langgraph.types import Command

from ..agent.models import Finding, NotFoundRecord, SearchRecord, Task, Verdict, VerdictStatus
from ..agent.state import active_findings, derive_task_status, revision_count
from ..ingest.models import Chunk
from ..llm.client import Usage
from ..observe.trace import TraceWriter, make_trace_wrapper
from ..retrieval.models import SearchHit
from ..retrieval.retriever import PaperRetriever
from ..verify.hard_checks import build_evidence_context, normalize_for_match, quote_in_text, run_hard_checks
from ..verify.judge import Judge, JudgeUnavailable


@dataclass(frozen=True)
class ToolConfig:
    min_quote_words: int = 5
    max_neighbors: int = 2
    max_searches: int = 40
    max_revisions: int = 2


def format_tool_error(error: Exception) -> str:
    return json.dumps({"ok": False, "error": f"Internal tool error: {type(error).__name__}: {error}"})


def make_tool_node(tools: list, trace: TraceWriter | None = None, paper_id: str | None = None) -> ToolNode:
    wrapper = make_trace_wrapper(trace, paper_id) if trace else None
    return ToolNode(tools, handle_tool_errors=format_tool_error, wrap_tool_call=wrapper)


def _dump(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _reject(reason: str) -> str:
    return _dump({"ok": False, "error": reason})


def _command(runtime: ToolRuntime, payload: dict[str, Any], **update: Any) -> Command:
    message = ToolMessage(_dump(payload), tool_call_id=runtime.tool_call_id)
    return Command(update={**update, "messages": [message]})


def _new_finding_id(paper_id: str, tool_call_id: str) -> str:
    """同一轮的并行调用看到的是同一份状态，不能用递增编号。"""
    return f"f_{paper_id}_{hashlib.sha1(tool_call_id.encode('utf-8')).hexdigest()[:8]}"


def _hit_payload(hit: SearchHit) -> dict[str, Any]:
    return {
        "chunk_id": hit.chunk_id,
        "section": " > ".join(hit.section_path),
        "pages": _pages(hit.page_start, hit.page_end),
        "kind": hit.kind,
        "score": round(hit.score, 3),
        "excerpt": hit.excerpt,
    }


def _pages(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}-{end}"


def make_tools(
    paper_id: str,
    tasks: list[Task],
    chunks: list[Chunk],
    retriever: PaperRetriever,
    judge: Judge,
    config: ToolConfig | None = None,
) -> list:
    """按论文创建工具。paper_id 绑定在闭包里，模型无法查询其他论文。"""
    config = config or ToolConfig()
    task_ids = {task.task_id for task in tasks}
    chunk_map = {chunk.chunk_id: chunk for chunk in chunks if chunk.paper_id == paper_id}
    sections = retriever.sections

    def evidence_text(chunk_ids: list[str], quote: str) -> str:
        """拼接所引 chunk。切分点可能在单词中间，所以带空格和不带空格的拼法都试。"""
        texts = [chunk_map[chunk_id].text for chunk_id in chunk_ids]
        spaced = " ".join(texts)
        if quote_in_text(quote, spaced):
            return spaced
        joined = "".join(texts)
        return joined if quote_in_text(quote, joined) else spaced

    @tool
    def search_papers(task_id: str, query: str, runtime: ToolRuntime, section: str | None = None, top_k: int = 5) -> Command | str:
        """Search this paper for chunks relevant to a task.

        Args:
            task_id: The task this search serves.
            query: Search query. Rephrase and search again if results are poor.
            section: Optional section title to search within.
            top_k: Number of results, up to 10.
        """
        if task_id not in task_ids:
            return _reject(f"Unknown task_id: {task_id}")
        if len(runtime.state.get("searches", [])) >= config.max_searches:
            return _reject("Search limit reached. Work with what you have or mark the task as not found.")
        result = retriever.search(query, section=section, top_k=top_k)
        record = SearchRecord(
            task_id=task_id,
            query=query,
            section=section,
            chunk_ids=[hit.chunk_id for hit in result.hits],
            filter_relaxed=result.filter_relaxed,
        )
        payload = {"ok": True, "filter_relaxed": result.filter_relaxed, "results": [_hit_payload(hit) for hit in result.hits]}
        return _command(runtime, payload, searches=[record])

    search_papers.description += f"\n\nSections in this paper: {json.dumps(sections, ensure_ascii=False)}"

    @tool
    def read_chunk(chunk_id: str, neighbors: int = 0) -> str:
        """Read the full text of a chunk, optionally with adjacent chunks.

        Read neighbors when a sentence looks cut off or lacks context.

        Args:
            chunk_id: Chunk to read.
            neighbors: Number of chunks to include on each side, up to 2.
        """
        chunk = chunk_map.get(chunk_id)
        if chunk is None:
            return _reject(f"Unknown chunk_id for this paper: {chunk_id}")
        ordered = sorted(chunk_map.values(), key=lambda item: item.order)
        position = next(index for index, item in enumerate(ordered) if item.chunk_id == chunk_id)
        count = max(0, min(neighbors, config.max_neighbors))
        selected = ordered[max(position - count, 0) : position + count + 1]
        return _dump(
            {
                "ok": True,
                "chunks": [
                    {
                        "chunk_id": item.chunk_id,
                        "section": " > ".join(item.section_path),
                        "pages": _pages(item.page_start, item.page_end),
                        "kind": item.kind.value,
                        "citable": item.retrievable,
                        "text": item.text,
                    }
                    for item in selected
                ],
            }
        )

    @tool
    def save_finding(
        task_id: str,
        claim: str,
        quote: str,
        chunk_ids: list[str],
        runtime: ToolRuntime,
        value: str | None = None,
        supersedes: str | None = None,
    ) -> Command | str:
        """Save one finding with its verbatim evidence.

        A finding must state exactly one fact. Split several facts into several findings.

        Args:
            task_id: The task this finding answers.
            claim: One factual statement based on the evidence.
            quote: Text copied verbatim from the cited chunks, at least 5 words.
            chunk_ids: Chunks containing the quote, in reading order.
            value: Optional short normalized value, such as a dataset name.
            supersedes: finding_id of an earlier finding that this one replaces.
        """
        findings: dict[str, Finding] = runtime.state.get("findings", {})
        if task_id not in task_ids:
            return _reject(f"Unknown task_id: {task_id}")
        if not claim.strip():
            return _reject("The claim is empty.")
        if not chunk_ids:
            return _reject("Cite at least one chunk.")
        unknown = [chunk_id for chunk_id in chunk_ids if chunk_id not in chunk_map]
        if unknown:
            return _reject(f"Unknown chunk_ids for this paper: {unknown}")
        not_citable = [chunk_id for chunk_id in chunk_ids if not chunk_map[chunk_id].retrievable]
        if not_citable:
            return _reject(f"These chunks are references or front matter and cannot be cited: {not_citable}")
        if len(normalize_for_match(quote).split()) < config.min_quote_words:
            return _reject(f"The quote must be at least {config.min_quote_words} words, copied verbatim.")
        if not quote_in_text(quote, evidence_text(chunk_ids, quote)):
            return _reject(
                "The quote does not appear verbatim in the cited chunks. Copy the exact text. "
                "If the quote continues into the next chunk, list every chunk in chunk_ids in reading order. "
                "Do not drop this finding: fix it and save it again."
            )

        if supersedes is not None:
            previous = findings.get(supersedes)
            if previous is None or previous.task_id != task_id:
                return _reject(f"Unknown finding to supersede for this task: {supersedes}")
            if previous not in active_findings(findings, task_id):
                return _reject(f"Finding {supersedes} has already been replaced.")
            if revision_count(findings, task_id) >= config.max_revisions:
                return _reject("The revision limit for this task has been reached. Do not retry this finding.")
        duplicate = _find_duplicate(findings, task_id, claim, quote)
        if duplicate:
            return _reject(f"This finding already exists: {duplicate}")

        finding = Finding(
            finding_id=_new_finding_id(paper_id, runtime.tool_call_id),
            task_id=task_id,
            paper_id=paper_id,
            claim=claim.strip(),
            quote=quote.strip(),
            chunk_ids=chunk_ids,
            page_start=min(chunk_map[chunk_id].page_start for chunk_id in chunk_ids),
            page_end=max(chunk_map[chunk_id].page_end for chunk_id in chunk_ids),
            value=value,
            supersedes=supersedes,
        )
        return _command(
            runtime,
            {"ok": True, "finding_id": finding.finding_id, "next": "Call verify_claim for this finding."},
            findings={finding.finding_id: finding},
        )

    @tool
    def verify_claim(finding_id: str, runtime: ToolRuntime) -> Command | str:
        """Verify a saved finding against its evidence and get the reason.

        Args:
            finding_id: The finding to verify.
        """
        findings: dict[str, Finding] = runtime.state.get("findings", {})
        finding = findings.get(finding_id)
        if finding is None:
            return _reject(f"Unknown finding_id: {finding_id}")
        if finding not in active_findings(findings):
            return _reject(f"Finding {finding_id} has been replaced by a newer finding.")
        existing = runtime.state.get("verdicts", {}).get(finding_id)
        if existing is not None:
            return _dump({"ok": True, "finding_id": finding_id, "status": existing.status.value, "reason": existing.reason, "cached": True})

        text = evidence_text(finding.chunk_ids, finding.quote)
        failure = run_hard_checks(finding.claim, finding.quote, text)
        usage = Usage()
        if failure:
            verdict = Verdict(finding_id=finding_id, status=VerdictStatus.UNSUPPORTED, reason=failure.reason, layer="hard_check")
        else:
            try:
                section = " > ".join(chunk_map[finding.chunk_ids[0]].section_path)
                result = judge.judge(finding.claim, finding.quote, build_evidence_context(finding.quote, text), section)
                usage = result.usage
                verdict = Verdict(finding_id=finding_id, status=result.status, reason=result.reason, layer="llm_judge")
            except JudgeUnavailable as error:
                verdict = Verdict(
                    finding_id=finding_id,
                    status=VerdictStatus.NOT_LLM_VERIFIED,
                    reason=f"The judge is unavailable, so this finding is not verified: {error}",
                    layer="hard_check",
                )
        payload = {"ok": True, "finding_id": finding_id, "status": verdict.status.value, "reason": verdict.reason}
        return _command(runtime, payload, verdicts={finding_id: verdict}, usage=usage)

    @tool
    def mark_not_found(task_id: str, reason: str, runtime: ToolRuntime) -> Command | str:
        """Record that this paper does not contain an answer for a task, after searching.

        Args:
            task_id: The task with no answer in this paper.
            reason: Why you concluded that the paper has no answer.
        """
        if task_id not in task_ids:
            return _reject(f"Unknown task_id: {task_id}")
        queries = [record.query for record in runtime.state.get("searches", []) if record.task_id == task_id]
        if not queries:
            return _reject("Search for this task before marking it as not found.")
        state = runtime.state
        status = derive_task_status(task_id, state.get("findings", {}), state.get("verdicts", {}), {}, config.max_revisions)
        if status.value == "completed":
            return _reject("This task already has a supported finding.")
        record = NotFoundRecord(task_id=task_id, reason=reason, queries=queries)
        return _command(runtime, {"ok": True, "task_id": task_id, "searched_queries": queries}, not_found={task_id: record})

    return [search_papers, read_chunk, save_finding, verify_claim, mark_not_found]


def _find_duplicate(findings: dict[str, Finding], task_id: str, claim: str, quote: str) -> str | None:
    for finding in active_findings(findings, task_id):
        same_claim = normalize_for_match(finding.claim).lower() == normalize_for_match(claim).lower()
        same_quote = normalize_for_match(finding.quote).lower() == normalize_for_match(quote).lower()
        if same_claim and same_quote:
            return finding.finding_id
    return None
