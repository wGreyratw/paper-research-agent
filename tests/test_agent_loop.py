"""用脚本化假模型按预定顺序调用工具，覆盖循环的各条路径，不调用真实 LLM。"""

import json

import httpx
import numpy as np
import openai
import pytest
from langchain_core.messages import AIMessage

from deep_research_agent.agent.graph import LoopConfig, run_paper_agent
from deep_research_agent.agent.messages import response_to_message, to_openai_messages
from deep_research_agent.agent.models import Task, TaskStatus, VerdictStatus
from deep_research_agent.ingest.models import Chunk, ChunkKind, SectionType
from deep_research_agent.llm.client import LLMResponse, ToolCall, Usage
from deep_research_agent.observe import TraceWriter
from deep_research_agent.retrieval import PaperRetriever
from deep_research_agent.verify import JudgeResult

TASK = "paper_001.sq_1"
TASK_2 = "paper_001.sq_2"
FULL_QUOTE = "possibly incorporating intermediate auxiliary losses"


class FakeEncoder:
    name = "fake"

    def encode(self, texts):
        return np.ones((len(texts), 3), dtype=np.float32) / np.sqrt(3)


class SequenceJudge:
    def __init__(self, *statuses):
        self.statuses = list(statuses)
        self.claims = []

    def judge(self, claim, quote, context, section=None):
        self.claims.append(claim)
        status = self.statuses.pop(0) if self.statuses else VerdictStatus.SUPPORTED
        return JudgeResult(status, f"reason for {status.value}", False, Usage(prompt_tokens=5, completion_tokens=1, calls=1))


class ScriptedLLM:
    """每一项是一轮：工具调用列表，或最终文本。记录收到的请求。"""

    def __init__(self, *turns):
        self.turns = list(turns)
        self.requests = []

    def chat(self, messages, **kwargs):
        self.requests.append({"messages": [dict(message) for message in messages], **kwargs})
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        usage = Usage(prompt_tokens=100, completion_tokens=10, calls=1)
        if isinstance(turn, str):
            return LLMResponse(content=turn, reasoning_content=None, usage=usage, model="fake")
        calls = [
            ToolCall(id=f"call_{len(self.requests)}_{index}", name=name, raw_arguments=json.dumps(args), arguments=args)
            for index, (name, args) in enumerate(turn)
        ]
        return LLMResponse(content=None, reasoning_content=None, tool_calls=calls, usage=usage, model="fake")


def chunk(number, text, retrievable=True):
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
        retrievable=retrievable,
    )


CHUNKS = [
    chunk(1, "We train modules in conjunction in the future, possibly incorporating intermediat"),
    chunk(2, "e auxiliary losses. This is the rest of the sentence."),
    chunk(3, f"Another chunk mentions {FULL_QUOTE} directly for this work."),
]
TASKS = [Task(task_id=TASK, paper_id="paper_001", sub_question_id="sq_1", question="future work?")]


def run(llm, judge=None, tasks=TASKS, config=None, trace=None):
    return run_paper_agent(
        "paper_001",
        "A Paper Title",
        tasks,
        CHUNKS,
        PaperRetriever(CHUNKS, FakeEncoder()),
        llm,
        judge or SequenceJudge(),
        config or LoopConfig(),
        trace,
    )


def search(task=TASK, query="future work"):
    return ("search_papers", {"task_id": task, "query": query})


def save(claim="They may use intermediate auxiliary losses.", quote=FULL_QUOTE, chunks=("paper_001_c0003",), task=TASK, **extra):
    return ("save_finding", {"task_id": task, "claim": claim, "quote": quote, "chunk_ids": list(chunks), **extra})


class AdaptiveLLM(ScriptedLLM):
    """脚本里的函数可以读取上一轮工具结果，用来拿到生成的 finding_id。"""

    def chat(self, messages, **kwargs):
        if self.turns and callable(self.turns[0]):
            builder = self.turns.pop(0)
            tool_outputs = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
            self.turns.insert(0, builder(tool_outputs))
        return super().chat(messages, **kwargs)


def last_finding_id(outputs):
    return [item["finding_id"] for item in outputs if item.get("finding_id") and "next" in item][-1]


def verify_last():
    return lambda outputs: [("verify_claim", {"finding_id": last_finding_id(outputs)})]


def test_happy_path_completes():
    llm = AdaptiveLLM([search()], [("read_chunk", {"chunk_id": "paper_001_c0003"})], [save()], verify_last(), "All done.")
    result = run(llm)
    assert result.stop_reason == "completed"
    assert result.task_status[TASK] == TaskStatus.COMPLETED
    assert result.turns == 5
    assert result.usage.calls == 6  # 5 轮 LLM 加 1 次判定
    assert len(result.searches) == 1


def test_quote_spanning_word_split_across_chunks():
    """回归：切分点在单词中间时，完整引用曾因多拼一个空格而被拒。"""
    llm = AdaptiveLLM([search()], [save(chunks=("paper_001_c0001", "paper_001_c0002"))], verify_last(), "Done.")
    judge = SequenceJudge()
    result = run(llm, judge)
    assert result.task_status[TASK] == TaskStatus.COMPLETED
    assert next(iter(result.findings.values())).page_end == 2


def test_rejected_quote_tells_model_how_to_fix_it():
    llm = ScriptedLLM([search()], [save(chunks=("paper_001_c0001",))], [("mark_not_found", {"task_id": TASK, "reason": "x"})], "Done.")
    run(llm)
    reply = next(json.loads(m["content"]) for m in llm.requests[2]["messages"] if m["role"] == "tool" and "ok\": false" in m["content"])
    assert "list every chunk" in reply["error"]


def test_gate_rejects_early_finish_then_continues():
    llm = AdaptiveLLM("I am done.", [search()], [save()], verify_last(), "Done now.")
    result = run(llm)
    assert result.stop_reason == "completed"
    rejection = next(m for m in llm.requests[1]["messages"] if "Cannot finish yet" in str(m.get("content")))
    assert TASK in rejection["content"]


def test_gate_rejects_unverified_finding():
    llm = AdaptiveLLM([search()], [save()], "Done.", verify_last(), "Done.")
    assert run(llm).stop_reason == "completed"
    assert any("unverified" in str(m.get("content")) for m in llm.requests[3]["messages"])


def test_failed_verification_leads_to_correction():
    """核验失败的原因返回给模型，模型取代旧结论后通过。"""
    judge = SequenceJudge(VerdictStatus.UNSUPPORTED, VerdictStatus.SUPPORTED)
    llm = AdaptiveLLM(
        [search()],
        [save(claim="They plan intermediate training of modules.")],
        verify_last(),
        lambda outputs: [save(supersedes=last_finding_id(outputs))],
        verify_last(),
        "Done.",
    )
    result = run(llm, judge)
    assert result.stop_reason == "completed"
    assert result.task_status[TASK] == TaskStatus.COMPLETED
    assert judge.claims == ["They plan intermediate training of modules.", "They may use intermediate auxiliary losses."]
    tool_text = " ".join(m["content"] for m in llm.requests[3]["messages"] if m["role"] == "tool")
    assert "reason for unsupported" in tool_text
    assert len(result.findings) == 2


def test_revisions_exhausted_finishes_as_needs_review():
    judge = SequenceJudge(VerdictStatus.UNSUPPORTED, VerdictStatus.UNSUPPORTED, VerdictStatus.UNSUPPORTED)
    llm = AdaptiveLLM(
        [search()],
        [save(claim="Claim one about losses.")],
        verify_last(),
        lambda outputs: [save(claim="Claim two about losses.", supersedes=last_finding_id(outputs))],
        verify_last(),
        lambda outputs: [save(claim="Claim three about losses.", supersedes=last_finding_id(outputs))],
        verify_last(),
        "I cannot support this.",
    )
    result = run(llm, judge)
    assert result.stop_reason == "completed"
    assert result.task_status[TASK] == TaskStatus.NEEDS_REVIEW


def test_not_found_path():
    llm = ScriptedLLM([search()], [("mark_not_found", {"task_id": TASK, "reason": "not in paper"})], "No answer.")
    result = run(llm)
    assert result.stop_reason == "completed"
    assert result.task_status[TASK] == TaskStatus.NOT_FOUND


def test_turn_limit_marks_open_tasks_incomplete():
    llm = ScriptedLLM(*[[search(query=f"query {index}")] for index in range(5)])
    result = run(llm, config=LoopConfig(max_turns=3))
    assert result.stop_reason == "turn_limit"
    assert result.turns == 3
    assert result.task_status[TASK] == TaskStatus.INCOMPLETE
    assert llm.turns  # 没有继续调用模型


def test_cost_limit_stops_loop():
    # 假模型每轮 100 + 10 token，按未命中缓存约 $0.000042
    llm = ScriptedLLM(*[[search(query=f"query {index}")] for index in range(5)])
    result = run(llm, config=LoopConfig(max_cost_usd=0.00005))
    assert result.stop_reason == "cost_limit"
    assert result.turns == 2
    assert result.task_status[TASK] == TaskStatus.INCOMPLETE


def test_cached_tokens_do_not_exhaust_cost_budget():
    """回归：曾按累计 token 限制，大量便宜的缓存命中会提前耗尽预算。"""

    class CachedLLM(ScriptedLLM):
        def chat(self, messages, **kwargs):
            response = super().chat(messages, **kwargs)
            usage = Usage(prompt_tokens=100_000, cache_hit_tokens=100_000, cache_miss_tokens=0, completion_tokens=0, calls=1)
            return LLMResponse(content=response.content, reasoning_content=None, tool_calls=response.tool_calls, usage=usage)

    llm = CachedLLM([search()], [("mark_not_found", {"task_id": TASK, "reason": "x"})], "Done.")
    result = run(llm, config=LoopConfig(max_cost_usd=0.01))
    assert result.stop_reason == "completed"
    assert result.usage.prompt_tokens == 300_000


def test_repeated_identical_calls_stop_loop():
    llm = ScriptedLLM(*[[search()] for _ in range(10)])
    result = run(llm, config=LoopConfig(max_repeated_calls=2))
    assert result.stop_reason == "repeated_calls"
    assert result.turns == 3
    assert result.task_status[TASK] == TaskStatus.INCOMPLETE


def test_retryable_llm_error_keeps_progress():
    error = openai.APITimeoutError(request=httpx.Request("POST", "https://example.test"))
    llm = ScriptedLLM([search()], error)
    result = run(llm)
    assert result.stop_reason.startswith("llm_error")
    assert len(result.searches) == 1
    assert result.task_status[TASK] == TaskStatus.INCOMPLETE


def test_authentication_error_is_raised():
    request = httpx.Request("POST", "https://example.test")
    error = openai.AuthenticationError("bad key", response=httpx.Response(401, request=request), body=None)
    with pytest.raises(openai.AuthenticationError):
        run(ScriptedLLM(error))


def test_multiple_tasks_all_required():
    tasks = TASKS + [Task(task_id=TASK_2, paper_id="paper_001", sub_question_id="sq_2", question="other?")]
    llm = ScriptedLLM(
        [search()],
        [("mark_not_found", {"task_id": TASK, "reason": "none"})],
        "Done.",
        [search(TASK_2)],
        [("mark_not_found", {"task_id": TASK_2, "reason": "none"})],
        "Done.",
    )
    result = run(llm, tasks=tasks)
    assert result.stop_reason == "completed"
    assert set(result.task_status.values()) == {TaskStatus.NOT_FOUND}


def test_request_prefix_is_stable_and_status_note_is_temporary():
    llm = ScriptedLLM([search()], [search(query="second")], [("mark_not_found", {"task_id": TASK, "reason": "x"})], "Done.")
    run(llm)
    first, second = llm.requests[0]["messages"], llm.requests[1]["messages"]
    assert first[-1]["content"].startswith("[Status from the system]")
    # 除末尾的状态提示外，上一轮请求必须是下一轮的前缀
    assert second[: len(first) - 1] == first[:-1]
    assert sum("[Status from the system]" in str(m.get("content")) for m in second) == 1


def test_tools_and_thinking_are_passed():
    llm = ScriptedLLM([search()], [("mark_not_found", {"task_id": TASK, "reason": "x"})], "Done.")
    run(llm)
    request = llm.requests[0]
    assert request["thinking"] is False
    assert {tool["function"]["name"] for tool in request["tools"]} == {
        "search_papers", "read_chunk", "save_finding", "verify_claim", "mark_not_found",
    }
    assert request["messages"][0]["role"] == "system"
    assert "A Paper Title" in request["messages"][1]["content"] and TASK in request["messages"][1]["content"]


def test_invalid_json_arguments_return_error_to_model():
    class BadArguments(ScriptedLLM):
        def chat(self, messages, **kwargs):
            if not self.requests:
                self.requests.append({"messages": list(messages), **kwargs})
                self.turns.pop(0)
                call = ToolCall(id="bad", name="read_chunk", raw_arguments="{broken", arguments=None)
                return LLMResponse(content=None, reasoning_content=None, tool_calls=[call], usage=Usage(calls=1))
            return super().chat(messages, **kwargs)

    llm = BadArguments("placeholder", [search()], [("mark_not_found", {"task_id": TASK, "reason": "x"})], "Done.")
    assert run(llm).stop_reason == "completed"
    tool_message = next(m for m in llm.requests[1]["messages"] if m["role"] == "tool")
    assert json.loads(tool_message["content"])["ok"] is False
    # 回传给接口的仍是模型的原始参数文本
    assistant = next(m for m in llm.requests[1]["messages"] if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["function"]["arguments"] == "{broken"


def test_reasoning_content_is_sent_back():
    response = LLMResponse(
        content=None,
        reasoning_content="thinking here",
        tool_calls=[ToolCall(id="a", name="t", raw_arguments='{"x":  1}', arguments={"x": 1})],
    )
    converted = to_openai_messages([response_to_message(response)])[0]
    assert converted["reasoning_content"] == "thinking here"
    assert converted["tool_calls"][0]["function"]["arguments"] == '{"x":  1}'


def test_plain_message_has_no_tool_fields():
    converted = to_openai_messages([AIMessage(content="hi")])[0]
    assert converted == {"role": "assistant", "content": "hi"}


def test_trace_contains_llm_tool_and_gate_events(tmp_path):
    trace = TraceWriter(tmp_path / "trace.jsonl")
    run(ScriptedLLM("Early.", [search()], [("mark_not_found", {"task_id": TASK, "reason": "x"})], "Done."), trace=trace)
    events = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    kinds = [event["event"] for event in events]
    assert kinds.count("llm") == 4 and kinds.count("tool_call") == 2 and kinds.count("gate") == 2
    gates = [event for event in events if event["event"] == "gate"]
    assert gates[0]["missing"] and gates[1]["missing"] == []
