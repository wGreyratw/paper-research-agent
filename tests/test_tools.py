"""在真实的 ToolNode 和 StateGraph 里测试工具，确认并行调用和 reducer 按设计工作。"""

import json

import numpy as np
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, StateGraph

from deep_research_agent.agent.models import Task, TaskStatus, VerdictStatus
from deep_research_agent.agent.state import PaperAgentState, derive_task_status
from deep_research_agent.ingest.models import Chunk, ChunkKind, SectionType
from deep_research_agent.observe import TraceWriter
from deep_research_agent.retrieval import PaperRetriever
from deep_research_agent.tools import ToolConfig, format_tool_error, make_tool_node, make_tools
from deep_research_agent.verify import JudgeResult, JudgeUnavailable
from deep_research_agent.llm.client import Usage

TASK = "paper_001.sq_1"
QUOTE = "possibly incorporating intermediate auxiliary losses"


class FakeEncoder:
    name = "fake"

    def encode(self, texts):
        return np.ones((len(texts), 3), dtype=np.float32) / np.sqrt(3)


class FakeJudge:
    def __init__(self, status=VerdictStatus.SUPPORTED, error=None):
        self.status = status
        self.error = error
        self.calls = []

    def judge(self, claim, quote, context, section=None):
        self.calls.append((claim, quote, context, section))
        if self.error:
            raise self.error
        return JudgeResult(self.status, "judge reason", False, Usage(prompt_tokens=7, completion_tokens=3, calls=1))


def make_chunk(number, text, retrievable=True, section="Conclusion", paper="paper_001"):
    return Chunk(
        chunk_id=f"{paper}_c{number:04d}",
        paper_id=paper,
        doc_id="d",
        order=number,
        kind=ChunkKind.TEXT,
        text=text,
        section_title=section,
        section_path=[section],
        section_type=SectionType.CONCLUSION if retrievable else SectionType.REFERENCES,
        page_start=number,
        page_end=number,
        retrievable=retrievable,
    )


CHUNKS = [
    make_chunk(1, "In the future we plan to train modules jointly, possibly incorporating intermediate"),
    make_chunk(2, "auxiliary losses. The F1 score of the model is 68.62 on the test set."),
    make_chunk(3, f"Then we study {QUOTE} in detail for our model."),
    make_chunk(4, "[1] A reference entry about auxiliary losses and other things.", retrievable=False, section="References"),
]


@pytest.fixture
def harness():
    def build(judge=None, config=None, trace=None):
        judge = judge or FakeJudge()
        tasks = [Task(task_id=TASK, paper_id="paper_001", sub_question_id="sq_1", question="future?")]
        retriever = PaperRetriever(CHUNKS, FakeEncoder())
        tools = make_tools("paper_001", tasks, CHUNKS, retriever, judge, config)
        graph = StateGraph(PaperAgentState)
        graph.add_node("tools", make_tool_node(tools, trace, "paper_001"))
        graph.add_edge(START, "tools")
        graph.add_edge("tools", END)
        app = graph.compile()

        class Runner:
            state = {"messages": [HumanMessage("start")], "paper_id": "paper_001", "tasks": tasks}
            tools_list = tools

            def call(self, *calls):
                """calls: (工具名, 参数)。同一次传入多个即并行调用。"""
                tool_calls = [
                    {"name": name, "args": args, "id": f"call_{len(self.state['messages'])}_{index}", "type": "tool_call"}
                    for index, (name, args) in enumerate(calls)
                ]
                self.state = app.invoke({**self.state, "messages": [AIMessage(content="", tool_calls=tool_calls)]})
                replies = self.state["messages"][-len(calls):]
                return [json.loads(message.content) for message in replies]

            def one(self, name, **args):
                return self.call((name, args))[0]

            def status(self, **kwargs):
                return derive_task_status(
                    TASK,
                    self.state.get("findings", {}),
                    self.state.get("verdicts", {}),
                    self.state.get("not_found", {}),
                    **kwargs,
                )

        return Runner()

    return build


def save_args(**overrides):
    return {
        "task_id": TASK,
        "claim": "The authors may study intermediate auxiliary losses.",
        "quote": QUOTE,
        "chunk_ids": ["paper_001_c0003"],
        **overrides,
    }


def test_schemas_hide_runtime_and_list_sections(harness):
    schemas = {item["function"]["name"]: item["function"] for item in map(convert_to_openai_tool, harness().tools_list)}
    assert set(schemas) == {"search_papers", "read_chunk", "save_finding", "verify_claim", "mark_not_found"}
    for schema in schemas.values():
        assert "runtime" not in schema["parameters"]["properties"]
    assert "paper_id" not in schemas["search_papers"]["parameters"]["properties"]
    assert "Conclusion" in schemas["search_papers"]["description"]
    assert "References" not in schemas["search_papers"]["description"]
    assert set(schemas["save_finding"]["parameters"]["required"]) == {"task_id", "claim", "quote", "chunk_ids"}


def test_search_records_query_and_excludes_references(harness):
    runner = harness()
    reply = runner.one("search_papers", task_id=TASK, query="auxiliary losses")
    assert reply["ok"]
    assert "paper_001_c0004" not in [item["chunk_id"] for item in reply["results"]]
    record = runner.state["searches"][0]
    assert record.query == "auxiliary losses" and record.task_id == TASK


def test_search_rejects_unknown_task_and_limit(harness):
    runner = harness(config=ToolConfig(max_searches=1))
    assert not runner.one("search_papers", task_id="other", query="x")["ok"]
    assert runner.one("search_papers", task_id=TASK, query="x")["ok"]
    assert "limit" in runner.one("search_papers", task_id=TASK, query="y")["error"]


def test_read_chunk_with_neighbors_and_limits(harness):
    runner = harness()
    reply = runner.one("read_chunk", chunk_id="paper_001_c0002", neighbors=1)
    assert [item["chunk_id"] for item in reply["chunks"]] == ["paper_001_c0001", "paper_001_c0002", "paper_001_c0003"]
    assert len(runner.one("read_chunk", chunk_id="paper_001_c0001", neighbors=99)["chunks"]) == 3
    assert not runner.one("read_chunk", chunk_id="paper_002_c0001")["ok"]


def test_read_marks_references_as_not_citable(harness):
    reply = harness().one("read_chunk", chunk_id="paper_001_c0004")
    assert reply["chunks"][0]["citable"] is False


def test_save_finding_records_pages(harness):
    runner = harness()
    reply = runner.one("save_finding", **save_args())
    finding = runner.state["findings"][reply["finding_id"]]
    assert finding.page_start == 3 and finding.paper_id == "paper_001"
    assert runner.status() == TaskStatus.IN_REVIEW


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"task_id": "x"}, "Unknown task_id"),
        ({"claim": "  "}, "empty"),
        ({"chunk_ids": []}, "at least one"),
        ({"chunk_ids": ["paper_002_c0001"]}, "Unknown chunk_ids"),
        ({"chunk_ids": ["paper_001_c0004"]}, "cannot be cited"),
        ({"quote": "too short"}, "at least 5 words"),
        ({"quote": "this exact text is not in the chunk"}, "does not appear"),
        ({"supersedes": "missing"}, "Unknown finding"),
    ],
)
def test_save_finding_rejections(harness, overrides, message):
    runner = harness()
    reply = runner.one("save_finding", **save_args(**overrides))
    assert not reply["ok"] and message in reply["error"]
    assert not runner.state.get("findings")


def test_quote_may_span_adjacent_chunks(harness):
    reply = harness().one("save_finding", **save_args(chunk_ids=["paper_001_c0001", "paper_001_c0002"]))
    assert reply["ok"]


def test_duplicate_is_rejected(harness):
    runner = harness()
    assert runner.one("save_finding", **save_args())["ok"]
    assert "already exists" in runner.one("save_finding", **save_args())["error"]


def test_verify_supported_records_verdict_usage_and_caches(harness):
    judge = FakeJudge()
    runner = harness(judge)
    finding_id = runner.one("save_finding", **save_args())["finding_id"]
    reply = runner.one("verify_claim", finding_id=finding_id)
    assert reply["status"] == "supported"
    assert runner.state["verdicts"][finding_id].layer == "llm_judge"
    assert runner.state["usage"].calls == 1
    assert runner.status() == TaskStatus.COMPLETED

    again = runner.one("verify_claim", finding_id=finding_id)
    assert again["cached"] is True
    assert len(judge.calls) == 1


def test_hard_check_failure_skips_judge(harness):
    judge = FakeJudge()
    runner = harness(judge)
    finding_id = runner.one("save_finding", **save_args(claim="They study 99 auxiliary losses."))["finding_id"]
    reply = runner.one("verify_claim", finding_id=finding_id)
    assert reply["status"] == "unsupported" and "Numbers" in reply["reason"]
    assert runner.state["verdicts"][finding_id].layer == "hard_check"
    assert judge.calls == []


def test_judge_receives_surrounding_context(harness):
    judge = FakeJudge()
    runner = harness(judge)
    finding_id = runner.one("save_finding", **save_args())["finding_id"]
    runner.one("verify_claim", finding_id=finding_id)
    assert "in detail for our model" in judge.calls[0][2]
    assert judge.calls[0][3] == "Conclusion"


def test_judge_unavailable_is_not_verified(harness):
    runner = harness(FakeJudge(error=JudgeUnavailable("down")))
    finding_id = runner.one("save_finding", **save_args())["finding_id"]
    reply = runner.one("verify_claim", finding_id=finding_id)
    assert reply["status"] == "not_llm_verified"
    assert runner.status() == TaskStatus.NEEDS_REVIEW


def test_revision_flow_and_limit(harness):
    runner = harness(FakeJudge(VerdictStatus.UNSUPPORTED), ToolConfig(max_revisions=1))
    first = runner.one("save_finding", **save_args(claim="First claim about losses."))["finding_id"]
    runner.one("verify_claim", finding_id=first)
    assert runner.status(max_revisions=1) == TaskStatus.IN_REVIEW

    second = runner.one("save_finding", **save_args(claim="Second claim about losses.", supersedes=first))["finding_id"]
    assert "replaced" in runner.one("verify_claim", finding_id=first)["error"]
    assert "already been replaced" in runner.one("save_finding", **save_args(claim="Third.", supersedes=first))["error"]

    runner.one("verify_claim", finding_id=second)
    assert runner.status(max_revisions=1) == TaskStatus.NEEDS_REVIEW
    assert "revision limit" in runner.one("save_finding", **save_args(claim="Fourth.", supersedes=second))["error"]


def test_parallel_tool_calls_all_apply(harness):
    """一轮并行保存多条结论，互不覆盖，结论 ID 也不冲突。"""
    runner = harness()
    replies = runner.call(
        ("save_finding", save_args(claim="Claim one.")),
        ("save_finding", save_args(claim="Claim two.")),
        ("search_papers", {"task_id": TASK, "query": "future"}),
        ("search_papers", {"task_id": TASK, "query": "losses"}),
    )
    assert all(reply["ok"] for reply in replies)
    assert len(runner.state["findings"]) == 2
    assert len(runner.state["searches"]) == 2

    ids = list(runner.state["findings"])
    verified = runner.call(("verify_claim", {"finding_id": ids[0]}), ("verify_claim", {"finding_id": ids[1]}))
    assert all(reply["status"] == "supported" for reply in verified)
    assert len(runner.state["verdicts"]) == 2
    assert runner.state["usage"].calls == 2
    assert runner.state["usage"].prompt_tokens == 14


def test_every_tool_call_gets_paired_message_in_order(harness):
    runner = harness()
    runner.call(("read_chunk", {"chunk_id": "paper_001_c0001"}), ("save_finding", save_args()), ("read_chunk", {"chunk_id": "x"}))
    ai = runner.state["messages"][-4]
    replies = runner.state["messages"][-3:]
    assert [message.tool_call_id for message in replies] == [call["id"] for call in ai.tool_calls]


def test_mark_not_found_requires_real_search(harness):
    runner = harness()
    assert "Search for this task" in runner.one("mark_not_found", task_id=TASK, reason="nothing")["error"]
    runner.one("search_papers", task_id=TASK, query="future work")
    reply = runner.one("mark_not_found", task_id=TASK, reason="nothing")
    assert reply["searched_queries"] == ["future work"]
    assert runner.status() == TaskStatus.NOT_FOUND


def test_mark_not_found_rejected_when_answered(harness):
    runner = harness()
    runner.one("search_papers", task_id=TASK, query="x")
    finding_id = runner.one("save_finding", **save_args())["finding_id"]
    runner.one("verify_claim", finding_id=finding_id)
    assert "already has" in runner.one("mark_not_found", task_id=TASK, reason="r")["error"]


def test_invalid_arguments_return_to_model_without_crashing(harness):
    reply = harness().one("read_chunk", wrong=1)
    assert reply["ok"] is False
    assert "chunk_id" in reply["error"]


def test_internal_error_becomes_message_not_crash(harness):
    class Broken(FakeJudge):
        def judge(self, *args):
            raise ValueError("boom")

    runner = harness(Broken())
    finding_id = runner.one("save_finding", **save_args())["finding_id"]
    reply = runner.one("verify_claim", finding_id=finding_id)
    assert not reply["ok"] and "boom" in reply["error"]


def test_format_tool_error():
    assert "ValueError: x" in json.loads(format_tool_error(ValueError("x")))["error"]


def test_trace_records_calls(harness, tmp_path):
    trace = TraceWriter(tmp_path / "trace.jsonl")
    runner = harness(trace=trace)
    runner.call(("read_chunk", {"chunk_id": "paper_001_c0001"}), ("save_finding", save_args()))
    lines = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {line["tool"] for line in lines} == {"read_chunk", "save_finding"}
    assert all(line["paper_id"] == "paper_001" and "seconds" in line and line["output"] for line in lines)
    assert [line["step"] for line in lines] == [1, 2]
