"""测试覆盖度审查，以及它在循环中的路径。不调用真实 LLM。"""

import json

import httpx
import numpy as np
import openai
import pytest

from deep_research_agent.agent.graph import LoopConfig, pending_gaps, run_paper_agent
from deep_research_agent.agent.models import Finding, Task, TaskStatus, Verdict, VerdictStatus
from deep_research_agent.agent.review import Reviewer, ReviewGap, ReviewUnavailable, render_gaps_message
from deep_research_agent.ingest.models import Chunk, ChunkKind, SectionType
from deep_research_agent.llm.client import LLMResponse, ToolCall, Usage
from deep_research_agent.observe import TraceWriter
from deep_research_agent.retrieval import PaperRetriever
from deep_research_agent.verify import JudgeResult

TASK = "paper_001.future"
MAIN = "paper_001_c0001"
MINOR = "paper_001_c0002"
MAIN_QUOTE = "train modules jointly with intermediate auxiliary losses"
MINOR_QUOTE = "selecting more advanced methods is expected to help"


class FakeEncoder:
    name = "fake"

    def encode(self, texts):
        return np.ones((len(texts), 3), dtype=np.float32) / np.sqrt(3)


def chunk(number, text):
    return Chunk(
        chunk_id=f"paper_001_c{number:04d}",
        paper_id="paper_001",
        doc_id="d",
        order=number,
        kind=ChunkKind.TEXT,
        text=text,
        section_title="Conclusion",
        section_path=["Conclusion"],
        section_type=SectionType.CONCLUSION,
        page_start=number,
        page_end=number,
        retrievable=True,
    )


CHUNKS = [
    chunk(1, f"In the future we will {MAIN_QUOTE} for this future work."),
    chunk(2, f"Also, {MINOR_QUOTE} in future work."),
    chunk(3, "An unrelated future sentence about something else entirely."),
]
TASKS = [Task(task_id=TASK, paper_id="paper_001", sub_question_id="future", question="future work")]


class JsonLLM:
    """按顺序返回审查结果。"""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.requests = []

    def chat(self, messages, **kwargs):
        self.requests.append({"messages": [dict(m) for m in messages], **kwargs})
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        content = output if isinstance(output, str) else json.dumps(output)
        return LLMResponse(content=content, reasoning_content=None, usage=Usage(prompt_tokens=50, completion_tokens=5, calls=1))


class ScriptedLLM:
    def __init__(self, *turns):
        self.turns = list(turns)
        self.requests = []

    def chat(self, messages, **kwargs):
        self.requests.append({"messages": [dict(m) for m in messages], **kwargs})
        turn = self.turns.pop(0)
        if callable(turn):
            turn = turn([json.loads(m["content"]) for m in messages if m["role"] == "tool"])
        usage = Usage(prompt_tokens=100, completion_tokens=10, calls=1)
        if isinstance(turn, str):
            return LLMResponse(content=turn, reasoning_content=None, usage=usage)
        calls = [
            ToolCall(id=f"c{len(self.requests)}_{index}", name=name, raw_arguments=json.dumps(args), arguments=args)
            for index, (name, args) in enumerate(turn)
        ]
        return LLMResponse(content=None, reasoning_content=None, tool_calls=calls, usage=usage)


class AlwaysSupported:
    def judge(self, claim, quote, context, section=None):
        return JudgeResult(VerdictStatus.SUPPORTED, "ok", False, Usage(calls=1))


def retriever():
    return PaperRetriever(CHUNKS, FakeEncoder())


def search():
    return [("search_papers", {"task_id": TASK, "query": "future work"})]


def save(claim, quote, chunk_id):
    return [("save_finding", {"task_id": TASK, "claim": claim, "quote": quote, "chunk_ids": [chunk_id]})]


def verify_last(outputs):
    finding_id = [item["finding_id"] for item in outputs if "next" in item][-1]
    return [("verify_claim", {"finding_id": finding_id})]


MINOR_FINDING = ("Advanced methods may help.", MINOR_QUOTE, MINOR)
MAIN_FINDING = ("They will use auxiliary losses.", MAIN_QUOTE, MAIN)


def finding_state(*items):
    findings, verdicts = {}, {}
    for index, (claim, quote, chunk_id) in enumerate(items):
        finding_id = f"f{index}"
        findings[finding_id] = Finding(
            finding_id=finding_id, task_id=TASK, paper_id="paper_001", claim=claim, quote=quote, chunk_ids=[chunk_id], page_start=1, page_end=1
        )
        verdicts[finding_id] = Verdict(finding_id=finding_id, status=VerdictStatus.SUPPORTED, reason="r", layer="llm_judge")
    return findings, verdicts


def gap(task_id=TASK, chunk_ids=(MAIN,), missing="The main direction is missing."):
    return {"task_id": task_id, "missing": missing, "chunk_ids": list(chunk_ids)}


def test_request_includes_findings_queries_and_independent_passages():
    llm = JsonLLM({"gaps": []})
    findings, verdicts = finding_state(MINOR_FINDING)
    Reviewer(llm, retriever()).review(TASKS, findings, verdicts, {}, [])
    payload = json.loads(llm.requests[0]["messages"][1]["content"])["tasks"][0]
    assert payload["verified_findings"][0]["claim"] == "Advanced methods may help."
    assert {item["chunk_id"] for item in payload["passages"]} >= {MAIN, MINOR}
    assert llm.requests[0]["json_mode"] is True
    assert "tools" not in llm.requests[0]


def test_unsupported_findings_are_not_shown_as_covered():
    llm = JsonLLM({"gaps": []})
    findings, verdicts = finding_state(MINOR_FINDING)
    verdicts["f0"] = verdicts["f0"].model_copy(update={"status": VerdictStatus.UNSUPPORTED})
    Reviewer(llm, retriever()).review(TASKS, findings, verdicts, {}, [])
    payload = json.loads(llm.requests[0]["messages"][1]["content"])["tasks"][0]
    assert payload["verified_findings"] == []


def test_valid_gap_is_returned():
    result = Reviewer(JsonLLM({"gaps": [gap()]}), retriever()).review(TASKS, {}, {}, {}, [])
    assert result.gaps == [ReviewGap(TASK, "The main direction is missing.", [MAIN])]
    assert result.usage.calls == 1


@pytest.mark.parametrize(
    "bad",
    [gap(task_id="other"), gap(chunk_ids=("paper_001_c9999",)), gap(chunk_ids=()), gap(missing="  ")],
)
def test_gaps_without_valid_evidence_are_discarded(bad):
    result = Reviewer(JsonLLM({"gaps": [bad]}), retriever()).review(TASKS, {}, {}, {}, [])
    assert result.gaps == [] and result.discarded == 1


def test_invalid_chunk_ids_are_filtered_from_a_valid_gap():
    result = Reviewer(JsonLLM({"gaps": [gap(chunk_ids=(MAIN, "bad"))]}), retriever()).review(TASKS, {}, {}, {}, [])
    assert result.gaps[0].chunk_ids == [MAIN]


def test_invalid_json_retries_and_sums_usage():
    result = Reviewer(JsonLLM("nope", {"gaps": []}), retriever()).review(TASKS, {}, {}, {}, [])
    assert result.gaps == [] and result.usage.calls == 2


def test_invalid_json_twice_is_unavailable():
    with pytest.raises(ReviewUnavailable):
        Reviewer(JsonLLM("nope", '{"gaps": 3}'), retriever()).review(TASKS, {}, {}, {}, [])


def test_api_error_is_unavailable():
    error = openai.APITimeoutError(request=httpx.Request("POST", "https://example.test"))
    with pytest.raises(ReviewUnavailable):
        Reviewer(JsonLLM(error), retriever()).review(TASKS, {}, {}, {}, [])


def test_gap_message_tells_model_it_may_reject_the_gap():
    message = render_gaps_message([ReviewGap(TASK, "Missing X.", [MAIN])])
    assert TASK in message and MAIN in message and "do not" in message


def run(llm, review_llm, config=None, trace=None):
    source = retriever()
    return run_paper_agent(
        "paper_001",
        "Title",
        TASKS,
        CHUNKS,
        source,
        llm,
        AlwaysSupported(),
        config or LoopConfig(),
        trace,
        Reviewer(review_llm, source) if review_llm else None,
    )


def minimal_answer(*finding):
    return [search(), save(*finding), verify_last]


def test_loop_without_reviewer_matches_gate_only_behavior():
    result = run(ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done."), None)
    assert result.stop_reason == "completed" and result.reviews == 0


def test_no_gap_ends_after_one_review():
    review_llm = JsonLLM({"gaps": []})
    result = run(ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done."), review_llm)
    assert result.stop_reason == "completed"
    assert result.reviews == 1 and result.unresolved_gaps == []
    assert result.usage.calls == 4 + 1 + 1  # 4 轮 LLM、1 次判定、1 次审查


def test_gap_sends_model_back_and_it_recovers_missing_finding():
    """目标场景：门禁放行了不完整的答案，审查发现遗漏，模型补上。"""
    review_llm = JsonLLM({"gaps": [gap()]}, {"gaps": []})
    llm = ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done.", save(*MAIN_FINDING), verify_last, "Done again.")
    result = run(llm, review_llm)
    assert result.stop_reason == "completed"
    assert result.reviews == 2
    assert {item.claim for item in result.findings.values()} == {MINOR_FINDING[0], MAIN_FINDING[0]}
    assert result.task_status[TASK] == TaskStatus.COMPLETED
    assert any("A review found" in str(m.get("content")) for m in llm.requests[4]["messages"])
    assert result.unresolved_gaps == []


def test_model_may_decline_a_false_gap():
    review_llm = JsonLLM({"gaps": [gap()]}, {"gaps": []})
    llm = ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done.", "That chunk does not answer the task.")
    result = run(llm, review_llm)
    assert result.stop_reason == "completed" and result.reviews == 2
    assert len(result.findings) == 1


def test_review_limit_stops_and_reports_unresolved_gap():
    review_llm = JsonLLM({"gaps": [gap()]}, {"gaps": [gap()]})
    llm = ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done.", "Still done.", "Done again.")
    result = run(llm, review_llm, LoopConfig(max_reviews=2))
    assert result.stop_reason == "completed"
    assert result.reviews == 2
    assert [item.task_id for item in result.unresolved_gaps] == [TASK]
    assert review_llm.outputs == []


def status_note(request):
    return request["messages"][-1]["content"]


def test_status_note_does_not_tell_model_to_stop_while_gap_is_open():
    """回归：实测中状态提示说“可以停止”，排在缺口消息之后，模型因此从不补结论。"""
    review_llm = JsonLLM({"gaps": [gap()]}, {"gaps": []})
    llm = ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done.", save(*MAIN_FINDING), verify_last, "Done again.")
    run(llm, review_llm)
    assert "stop calling tools" in status_note(llm.requests[3]) and "review gaps" not in status_note(llm.requests[3])
    assert "all tasks are resolved" not in status_note(llm.requests[4])
    assert "review gaps" in status_note(llm.requests[4]) and MAIN in status_note(llm.requests[4])
    assert "review gaps" not in status_note(llm.requests[6])
    assert "all tasks are resolved" in status_note(llm.requests[6])


def test_finding_saved_before_review_does_not_resolve_gap_in_same_chunk():
    """同一 chunk 可能有多个事实：审查前引用过它，不代表缺口已补上。"""
    review_llm = JsonLLM({"gaps": [gap(chunk_ids=(MINOR,))]}, {"gaps": [gap(chunk_ids=(MINOR,))]})
    llm = ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done.", "Declined.", "Declined again.")
    result = run(llm, review_llm)
    assert [item.chunk_ids for item in result.unresolved_gaps] == [[MINOR]]


def test_unsupported_new_finding_does_not_resolve_gap():
    class SupportFirstOnly(AlwaysSupported):
        calls = 0

        def judge(self, claim, quote, context, section=None):
            self.calls += 1
            status = VerdictStatus.SUPPORTED if self.calls == 1 else VerdictStatus.UNSUPPORTED
            return JudgeResult(status, "r", False, Usage(calls=1))

    review_llm = JsonLLM({"gaps": [gap()]})
    llm = ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done.", save(*MAIN_FINDING), verify_last, "Giving up.", "Giving up.", "Giving up.")
    source = retriever()
    result = run_paper_agent(
        "paper_001", "Title", TASKS, CHUNKS, source, llm, SupportFirstOnly(), LoopConfig(max_turns=7), None, Reviewer(review_llm, source)
    )
    assert [item.task_id for item in result.unresolved_gaps] == [TASK]


def test_gap_for_another_task_is_not_resolved_by_this_tasks_finding():
    other = "paper_001.other"
    state = {
        "findings": {
            "new": Finding(finding_id="new", task_id=TASK, paper_id="paper_001", claim="c", quote="q", chunk_ids=[MAIN], page_start=1, page_end=1)
        },
        "verdicts": {"new": Verdict(finding_id="new", status=VerdictStatus.SUPPORTED, reason="r", layer="llm_judge")},
        "review_gaps": [ReviewGap(other, "Missing.", [MAIN])],
        "findings_at_review": [],
    }
    assert pending_gaps(state) == state["review_gaps"]


def test_review_failure_does_not_lose_results():
    error = openai.APITimeoutError(request=httpx.Request("POST", "https://example.test"))
    result = run(ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done."), JsonLLM(error))
    assert result.stop_reason == "completed"
    assert result.reviews_skipped == 1
    assert result.task_status[TASK] == TaskStatus.COMPLETED


def test_no_review_when_budget_is_exhausted():
    review_llm = JsonLLM({"gaps": [gap()]})
    result = run(ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done."), review_llm, LoopConfig(max_turns=4))
    assert result.stop_reason == "completed"
    assert result.reviews == 0
    assert review_llm.requests == []


def test_gate_still_runs_after_review_gap():
    review_llm = JsonLLM({"gaps": [gap()]}, {"gaps": []})
    llm = ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done.", save(*MAIN_FINDING), "I will stop without verifying.", verify_last, "Done.")
    result = run(llm, review_llm)
    assert result.stop_reason == "completed"
    assert result.gate_rejections == 1
    assert len(result.verdicts) == 2


def test_review_is_traced(tmp_path):
    trace = TraceWriter(tmp_path / "trace.jsonl")
    run(ScriptedLLM(*minimal_answer(*MINOR_FINDING), "Done."), JsonLLM({"gaps": []}), trace=trace)
    events = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["event"] for event in events].count("review") == 1
