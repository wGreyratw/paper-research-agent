"""测试主图：规划、并行、合并、综合、校验和报告。不调用真实 LLM。"""

import importlib.util
import json
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import openai
import pytest

from deep_research_agent.agent import plan as plan_module
from deep_research_agent.agent import prompts as agent_prompts
from deep_research_agent.agent.graph import LoopConfig, PaperRunResult
from deep_research_agent.agent.models import Finding, Task, TaskStatus, Verdict, VerdictStatus
from deep_research_agent.agent.plan import Planner, PlanningError, SubQuestion, make_tasks
from deep_research_agent.agent.research import ResearchConfig, combine_results, has_budget, remaining_loop_config, run_research
from deep_research_agent.ingest.models import Chunk, ChunkKind, SectionType
from deep_research_agent.ingest.pipeline import IngestedPaper
from deep_research_agent.llm.client import LLMResponse, ToolCall, Usage
from deep_research_agent.retrieval import PaperRetriever
from deep_research_agent.synthesis import answer as answer_module
from deep_research_agent.synthesis import validate as validate_module
from deep_research_agent.synthesis import answer_review as answer_review_module
from deep_research_agent.synthesis.answer import Statement, Synthesizer, SynthesisUnavailable
from deep_research_agent.synthesis.answer_review import AnswerGap, AnswerReviewer, AnswerReviewUnavailable, coverage_table, make_followup_tasks
from deep_research_agent.synthesis.merge import merge_results
from deep_research_agent.synthesis.validate import AnswerValidator, CheckedStatement, check_statement
from deep_research_agent.agent.review import Reviewer
from deep_research_agent.report.writer import build_metrics
from deep_research_agent.verify import Judge, JudgeResult

P1, P2 = "paper_001", "paper_002"
QUOTE = {P1: "the first method improves recall on tweets", P2: "the second method improves precision on images"}
RETRYABLE = openai.APITimeoutError(request=httpx.Request("POST", "https://example.test"))


def chunk(paper_id, number, text):
    return Chunk(
        chunk_id=f"{paper_id}_c{number:04d}",
        paper_id=paper_id,
        doc_id=paper_id,
        order=number,
        kind=ChunkKind.TEXT,
        text=text,
        section_title="Results",
        section_path=["Results"],
        section_type=SectionType.CONCLUSION,
        page_start=3,
        page_end=3,
        retrievable=True,
    )


class FakeEncoder:
    name = "fake"

    def encode(self, texts):
        return np.ones((len(texts), 3), dtype=np.float32) / np.sqrt(3)


class Paper:
    """测试只用到 title。"""

    def __init__(self, title):
        self.title = title
        self.doc_id = title


def make_paper(paper_id):
    chunks = [chunk(paper_id, 1, f"In short, {QUOTE[paper_id]} in our study.")]
    return IngestedPaper(paper_id=paper_id, paper=Paper(f"Title {paper_id}"), chunks=chunks)


PAPERS = [make_paper(P1), make_paper(P2)]


def retrievers():
    return {paper.paper_id: PaperRetriever(paper.chunks, FakeEncoder()) for paper in PAPERS}


def response(content):
    return LLMResponse(content=content if isinstance(content, str) else json.dumps(content), reasoning_content=None, usage=Usage(prompt_tokens=10, completion_tokens=2, calls=1))


class AlwaysSupported:
    def judge(self, claim, quote, context, section=None):
        return JudgeResult(VerdictStatus.SUPPORTED, "ok", False, Usage(calls=1))


class FakeLLM:
    """按系统提示词路由。单篇循环按当前消息推断下一步，所以并行时也是确定的。"""

    def __init__(self, plan=None, answer=None, validate=None, not_found_papers=(), delay=0.0, check_answer=None, repair=None):
        self.plan = plan if plan is not None else {"sub_questions": [{"text": "What does this paper do?", "scope": "per_paper"}, {"text": "Compare them.", "scope": "cross_paper"}]}
        self.answer = answer
        self.validate = validate or (lambda request: {"status": "supported", "reason": "ok"})
        self.check_answer = check_answer or (lambda request: {"answers": True, "reason": "ok"})
        self.repair = repair or (lambda request: {"text": None})
        self.not_found_papers = not_found_papers
        self.delay = delay
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()
        self.calls = []

    def chat(self, messages, **kwargs):
        system = messages[0]["content"]
        in_loop = system == agent_prompts.SYSTEM_PROMPT
        if in_loop:
            # 只统计单篇循环的并发。回答校验有自己的线程池
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
        time.sleep(self.delay)
        try:
            if system == plan_module.SYSTEM_PROMPT:
                self.calls.append("plan")
                return response(self._next(self.plan))
            if system == answer_module.SYSTEM_PROMPT:
                self.calls.append("synthesize")
                return response(self._next(self.answer))
            if system == validate_module.SYSTEM_PROMPT:
                self.calls.append("validate")
                return response(self.validate(json.loads(messages[1]["content"])))
            if system == validate_module.ANSWER_CHECK_PROMPT:
                self.calls.append("check_answer")
                return response(self.check_answer(json.loads(messages[1]["content"])))
            if system == validate_module.REPAIR_PROMPT:
                self.calls.append("repair")
                return response(self.repair(json.loads(messages[1]["content"])))
            if system == agent_prompts.SYSTEM_PROMPT:
                self.calls.append("llm")
                return self._loop_turn(messages)
            self.calls.append("review")
            return response({"gaps": []})
        finally:
            if in_loop:
                with self.lock:
                    self.active -= 1

    @staticmethod
    def _next(value):
        if isinstance(value, list):
            value = value.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    def _loop_turn(self, messages):
        user = messages[1]["content"]
        paper_id = P1 if P1 in user else P2
        task_id = f"{paper_id}.sq_1"
        outputs = [json.loads(item["content"]) for item in messages if item["role"] == "tool"]
        chunk_id = f"{paper_id}_c0001"
        if paper_id in self.not_found_papers:
            steps = [("search_papers", {"task_id": task_id, "query": "method"}), ("mark_not_found", {"task_id": task_id, "reason": "No mention."})]
        else:
            saved = [item["finding_id"] for item in outputs if "next" in item]
            steps = [
                ("search_papers", {"task_id": task_id, "query": "method"}),
                ("save_finding", {"task_id": task_id, "claim": f"{paper_id} improves results.", "quote": QUOTE[paper_id], "chunk_ids": [chunk_id]}),
                ("verify_claim", {"finding_id": saved[-1] if saved else "none"}),
            ]
        if len(outputs) >= len(steps):
            return response("Done.")
        name, args = steps[len(outputs)]
        call = ToolCall(id=f"c{len(outputs)}", name=name, raw_arguments=json.dumps(args), arguments=args)
        return LLMResponse(content=None, reasoning_content=None, tool_calls=[call], usage=Usage(prompt_tokens=10, completion_tokens=2, calls=1))


def run(llm, tmp_path, name="run", **kwargs):
    config = kwargs.pop("config", ResearchConfig(use_review=False, max_followup_rounds=0))
    return run_research("How do these papers work?", PAPERS, retrievers(), llm, tmp_path / name, config, judge=AlwaysSupported(), **kwargs), tmp_path / name


class SynthesisFromFindings(FakeLLM):
    """综合请求里才知道结论 ID：给每条结论写一句事实，再写一句推断。"""

    def chat(self, messages, **kwargs):
        if messages[0]["content"] == answer_module.SYSTEM_PROMPT:
            self.calls.append("synthesize")
            findings = json.loads(messages[1]["content"])["findings"]
            self.requests = getattr(self, "requests", []) + [json.loads(messages[1]["content"])]
            statements = [
                {"text": f"{item['paper_id']} 提升了结果。", "kind": "fact", "finding_ids": [item["finding_id"]], "sub_question_id": "sq_1"}
                for item in findings
            ]
            if len(findings) >= 2:
                statements.append(
                    {"text": "两篇论文的方法侧重不同。", "kind": "inference", "finding_ids": [item["finding_id"] for item in findings], "sub_question_id": "sq_2"}
                )
            return response({"statements": statements})
        return super().chat(messages, **kwargs)


# ---------- 规划 ----------


def test_plan_assigns_ids_and_tasks_exclude_cross_paper():
    llm = FakeLLM()
    sub_questions, usage = Planner(llm).plan("q", {P1: "t"})
    assert [item.id for item in sub_questions] == ["sq_1", "sq_2"]
    assert usage.calls == 1
    tasks = make_tasks(sub_questions, [P1, P2])
    assert [task.task_id for task in tasks] == [f"{P1}.sq_1", f"{P2}.sq_1"]


@pytest.mark.parametrize(
    "bad",
    [
        {"sub_questions": []},
        {"sub_questions": [{"text": "c", "scope": "cross_paper"}]},
        {"sub_questions": [{"text": f"q{i}", "scope": "per_paper"} for i in range(7)]},
        {"sub_questions": [{"text": "q", "scope": "per_paper"}] + [{"text": "c", "scope": "cross_paper"}] * 3},
        {"sub_questions": [{"text": "q", "scope": "everything"}]},
        "not json",
    ],
)
def test_invalid_plan_is_retried_then_fails(bad):
    llm = FakeLLM(plan=[bad, bad])
    with pytest.raises(PlanningError):
        Planner(llm).plan("q", {P1: "t"})
    assert llm.calls == ["plan", "plan"]


def test_invalid_plan_recovers_on_retry():
    good = {"sub_questions": [{"text": "q", "scope": "per_paper"}]}
    sub_questions, usage = Planner(FakeLLM(plan=["nope", good])).plan("q", {P1: "t"})
    assert len(sub_questions) == 1 and usage.calls == 2


def test_plan_api_failure_is_planning_error():
    with pytest.raises(PlanningError):
        Planner(FakeLLM(plan=[RETRYABLE])).plan("q", {P1: "t"})


# ---------- 合并 ----------


def finding(finding_id, paper_id=P1, supersedes=None, claim="claim", quote="quote"):
    return Finding(
        finding_id=finding_id, task_id=f"{paper_id}.sq_1", paper_id=paper_id, claim=claim, quote=quote, chunk_ids=[f"{paper_id}_c0001"], page_start=3, page_end=4, supersedes=supersedes
    )


def verdict(finding_id, status):
    return Verdict(finding_id=finding_id, status=status, reason="r", layer="llm_judge")


def paper_result(paper_id, findings, verdicts, status=TaskStatus.COMPLETED, not_found=None):
    return PaperRunResult(
        paper_id=paper_id,
        findings={item.finding_id: item for item in findings},
        verdicts={item.finding_id: item for item in verdicts},
        not_found=not_found or {},
        searches=[],
        task_status={f"{paper_id}.sq_1": status},
        usage=Usage(),
        turns=1,
        stop_reason="completed",
    )


def test_merge_routes_findings_by_verdict():
    result = paper_result(
        P1,
        [finding("ok"), finding("part"), finding("bad"), finding("unchecked"), finding("judge_down"), finding("old"), finding("new", supersedes="old")],
        [
            verdict("ok", VerdictStatus.SUPPORTED),
            verdict("part", VerdictStatus.PARTIAL),
            verdict("bad", VerdictStatus.UNSUPPORTED),
            verdict("judge_down", VerdictStatus.NOT_LLM_VERIFIED),
            verdict("old", VerdictStatus.UNSUPPORTED),
            verdict("new", VerdictStatus.SUPPORTED),
        ],
    )
    merged = merge_results([result])
    assert {item.finding_id for item in merged.supported} == {"ok", "new"}
    assert {item.finding_id for item, _ in merged.rejected} == {"part", "bad", "unchecked", "judge_down"}


# ---------- 回答校验 ----------


def statement(text="paper_001 提升了结果。", kind="fact", ids=("a",), sub_question_id="sq_1"):
    return Statement(text=text, kind=kind, finding_ids=list(ids), sub_question_id=sub_question_id)


FINDINGS = {"a": finding("a", claim="Recall is 57.44."), "b": finding("b", P2, claim="Precision improves.")}


def validate(llm, statements, findings):
    return AnswerValidator(llm).validate("研究问题", statements, findings)


def test_valid_statement_passes_code_check():
    assert check_statement(statement("paper_001 的召回率为 57.44。"), FINDINGS) is None


@pytest.mark.parametrize(
    "bad",
    [
        statement(ids=("missing",)),
        statement(ids=()),
        statement(kind="inference"),
        statement(kind="inference", ids=("a", "a")),
        statement("paper_002 提升了结果。"),
        statement("paper_001 的召回率为 99.1。"),
    ],
)
def test_invalid_statements_fail_code_check(bad):
    assert check_statement(bad, FINDINGS)


def test_paper_id_digits_are_not_treated_as_numbers():
    assert check_statement(statement("paper_001 和 paper_002 都有提升。", ids=("a", "b")), FINDINGS) is None


def test_code_failure_skips_judge():
    llm = FakeLLM()
    checked, usage = validate(llm, [statement(ids=("missing",))], [FINDINGS["a"]])
    assert not checked[0].accepted and checked[0].layer == "code"
    assert llm.calls == [] and usage.calls == 0


@pytest.mark.parametrize("status", ["partial", "unsupported"])
def test_judge_rejection_removes_statement(status):
    llm = FakeLLM(validate=lambda request: {"status": status, "reason": "no"})
    checked, _ = validate(llm, [statement()], [FINDINGS["a"]])
    assert not checked[0].accepted and checked[0].layer == "llm_judge"


INFERENCE = dict(kind="inference", ids=("a", "b"), text="paper_001 和 paper_002 的侧重点不同。")
SUPPORTED = {"status": "supported", "reason": "ok"}
PARTIAL = {"status": "partial", "reason": "part"}


def voted(*verdicts, **kwargs):
    """按顺序返回判定，同时记录调用次数。"""
    remaining = list(verdicts)
    llm = FakeLLM(validate=lambda request: remaining.pop(0))
    checked, usage = validate(llm, [statement(**(kwargs or INFERENCE))], list(FINDINGS.values()))
    return checked[0], llm.calls.count("validate"), usage


def test_partial_inference_is_kept_when_two_more_votes_support_it():
    item, calls, usage = voted(PARTIAL, SUPPORTED, SUPPORTED)
    assert item.accepted and calls == 3 and usage.calls == 3
    assert "3 票中 2 票支持" in item.reason


def test_partial_inference_is_removed_when_a_later_vote_disagrees():
    item, calls, _ = voted(PARTIAL, PARTIAL)
    assert not item.accepted and calls == 2 and item.reason.startswith("partial")
    item, calls, _ = voted(PARTIAL, SUPPORTED, {"status": "unsupported", "reason": "no"})
    assert not item.accepted and calls == 3


def test_vote_failure_does_not_accept_the_statement():
    remaining = [PARTIAL, RETRYABLE]

    def verdict(request):
        value = remaining.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    checked, _ = validate(FakeLLM(validate=verdict), [statement(**INFERENCE)], list(FINDINGS.values()))
    assert not checked[0].accepted


@pytest.mark.parametrize(
    "first, kwargs",
    [
        (SUPPORTED, INFERENCE),
        ({"status": "unsupported", "reason": "no"}, INFERENCE),
        ({"status": "off_topic", "reason": "no"}, INFERENCE),
        (PARTIAL, {"kind": "fact", "ids": ("a",), "text": "paper_001 提升了结果。"}),
    ],
)
def test_only_partial_inferences_get_more_votes(first, kwargs):
    item, calls, _ = voted(first, **kwargs)
    assert calls == 1 and item.accepted == (first is SUPPORTED)


def test_judge_prompt_keeps_facts_strict_but_allows_own_judgments():
    prompt = validate_module.SYSTEM_PROMPT
    assert "every statement of fact about a paper still needs support" in prompt
    assert "do not need to state it or compare the approaches directly" in prompt
    assert "must not claim a measured comparison" in prompt


REWRITTEN = "paper_001 和 paper_002 的方法都改善了结果。"


def repair_with(rewrite=None, verdicts=(SUPPORTED,), first=PARTIAL, max_repairs=5, statements=None, cross_paper=frozenset({"sq_1"})):
    """先判定一次，再改写。verdicts 是改写后重新校验时的判定。"""
    remaining = list(verdicts)
    seen = []

    def judge(request):
        seen.append(request)
        return first if request["statement"] != REWRITTEN else remaining.pop(0)

    requests = []

    def repair(request):
        requests.append(request)
        return rewrite if rewrite is not None else {"text": REWRITTEN, "finding_ids": ["a", "b"]}

    llm = FakeLLM(validate=judge, repair=repair)
    validator = AnswerValidator(llm)
    items = statements or [statement(**INFERENCE)]
    checked = [CheckedStatement(item, False, "llm_judge", first["status"] + ": " + first["reason"]) for item in items]
    result, attempts, usage = validate_module.StatementRepairer(llm, validator, max_repairs=max_repairs).repair("研究问题", checked, list(FINDINGS.values()), cross_paper)
    return result, attempts, usage, requests, seen, llm


def test_repaired_inference_replaces_the_original_after_passing_validation():
    result, attempts, usage, *_ = repair_with()
    assert result[0].accepted and result[0].statement.text == REWRITTEN
    assert result[0].original == INFERENCE["text"]
    assert attempts[0].accepted and usage.calls == 2


def test_rewritten_statement_still_fails_if_the_judge_rejects_it():
    result, attempts, *_ = repair_with(verdicts=[{"status": "unsupported", "reason": "no"}])
    assert not result[0].accepted and result[0].statement.text == INFERENCE["text"]
    assert attempts[0].rewritten == REWRITTEN and not attempts[0].accepted


def test_rewriting_gets_only_one_chance():
    # 改写后再次判为 partial：多判两次，但不会再改写
    result, attempts, _, requests, *_ = repair_with(verdicts=[PARTIAL, PARTIAL])
    assert not result[0].accepted and len(attempts) == 1 and len(requests) == 1


def test_judge_does_not_see_the_original_or_the_reason_when_rechecking():
    *_, seen, _ = repair_with()
    assert seen[-1]["statement"] == REWRITTEN
    assert set(seen[-1]) == {"question", "statement", "kind", "cited_findings"}


def test_rewriter_sees_the_reason_and_all_findings():
    *_, requests, _, _ = repair_with()
    assert requests[0]["checker_reason"] == "partial: part"
    assert {item["finding_id"] for item in requests[0]["findings"]} == {"a", "b"}


def test_rewriter_can_give_up():
    result, attempts, *_ = repair_with(rewrite={"text": None})
    assert not result[0].accepted and attempts[0].rewritten is None


def test_rewritten_statement_with_invented_number_fails_code_check():
    result, attempts, *_ = repair_with(rewrite={"text": "paper_001 和 paper_002 都提升了 99.1。", "finding_ids": ["a", "b"]})
    assert not result[0].accepted and not attempts[0].accepted


def test_repair_failure_keeps_the_statement_removed():
    def fail(request):
        raise RETRYABLE

    llm = FakeLLM(repair=fail)
    item = CheckedStatement(statement(**INFERENCE), False, "llm_judge", "partial: part")
    result, attempts, _ = validate_module.StatementRepairer(llm, AnswerValidator(llm)).repair("研究问题", [item], list(FINDINGS.values()), {"sq_1"})
    assert not result[0].accepted and attempts[0].rewritten is None


@pytest.mark.parametrize(
    "item",
    [
        CheckedStatement(statement(**INFERENCE), False, "llm_judge", "unsupported: no"),
        CheckedStatement(statement(**INFERENCE), False, "relevance", "off_topic: no"),
        CheckedStatement(statement(**INFERENCE), False, "code", "partial: code"),
        CheckedStatement(statement(**INFERENCE), False, "judge_unavailable", "partial: gone"),
        CheckedStatement(statement(), False, "llm_judge", "partial: fact"),
        CheckedStatement(statement(**INFERENCE), True, "llm_judge", "partial: accepted"),
    ],
)
def test_only_partial_inferences_are_rewritten(item):
    llm = FakeLLM()
    _, attempts, usage = validate_module.StatementRepairer(llm, AnswerValidator(llm)).repair("研究问题", [item], list(FINDINGS.values()), {"sq_1"})
    assert attempts == [] and usage.calls == 0


def test_only_cross_paper_inferences_are_rewritten_within_the_limit():
    """回归：单篇的句子也被改写成结论，同一结论在回答里重复了几遍。"""
    per_paper = statement(**{**INFERENCE, "text": "paper_001 和 paper_002 其一。"}, sub_question_id="sq_1")
    cross = statement(**{**INFERENCE, "text": "paper_001 和 paper_002 其二。"}, sub_question_id="sq_2")
    _, attempts, *_ = repair_with(statements=[per_paper, cross], cross_paper={"sq_2"})
    assert [item.original for item in attempts] == [cross.text]
    other = statement(**{**INFERENCE, "text": "paper_001 和 paper_002 其三。"}, sub_question_id="sq_2")
    _, attempts, *_ = repair_with(statements=[cross, other], max_repairs=1, cross_paper={"sq_2"})
    assert len(attempts) == 1


def test_rewrite_much_longer_than_the_original_is_not_used():
    """回归：改写把多条结论塞进一句话，超过 200 字。"""
    long_text = "paper_001 和 paper_002 " + "都有很长的说明" * 30 + "。"
    result, attempts, _, _, seen, _ = repair_with(rewrite={"text": long_text, "finding_ids": ["a", "b"]})
    assert not result[0].accepted and attempts[0].reason == "改写后过长"
    assert seen == []  # 过长的改写不会送去判定，省下这次调用


def test_prompts_keep_rewrites_faithful_and_block_absence_claims():
    assert "Do not turn it into a different point" in validate_module.REPAIR_PROMPT
    assert "Do not mention the findings" in validate_module.REPAIR_PROMPT
    assert "does not report or lacks something" in validate_module.SYSTEM_PROMPT
    assert "Numbers from different experiments" in validate_module.SYSTEM_PROMPT


def test_off_topic_statement_is_removed_and_labeled():
    llm = FakeLLM(validate=lambda request: {"status": "off_topic", "reason": "other dataset"})
    checked, _ = validate(llm, [statement()], [FINDINGS["a"]])
    assert not checked[0].accepted and checked[0].off_topic and checked[0].layer == "relevance"


def test_judge_sees_the_research_question_but_not_the_sub_question():
    """回归：未来工作的句子被归到局限子问题后，曾被判为不切题。"""
    seen = []

    def capture(request):
        seen.append(request)
        return {"status": "supported", "reason": "ok"}

    validate(FakeLLM(validate=capture), [statement()], [FINDINGS["a"]])
    assert seen[0]["question"] == "研究问题" and "sub_question" not in seen[0]


def test_judge_failure_does_not_accept_statement():
    def fail(request):
        raise RETRYABLE

    checked, _ = validate(FakeLLM(validate=fail), [statement()], [FINDINGS["a"]])
    assert not checked[0].accepted and checked[0].layer == "judge_unavailable"


def test_judge_sees_only_cited_findings():
    seen = []

    def capture(request):
        seen.append(request)
        return {"status": "supported", "reason": "ok"}

    validate(FakeLLM(validate=capture), [statement()], list(FINDINGS.values()))
    assert [item["paper_id"] for item in seen[0]["cited_findings"]] == [P1]


def test_order_of_statements_is_kept():
    statements = [statement(f"第{n}句 paper_001。") for n in "一二三四五六"]
    checked, _ = validate(FakeLLM(), statements, [FINDINGS["a"]])
    assert [item.statement.text for item in checked] == [item.text for item in statements]


# ---------- 综合 ----------


def test_synthesizer_receives_only_given_findings_without_quotes():
    llm = SynthesisFromFindings()
    Synthesizer(llm).synthesize(
        "q",
        [SubQuestion(id="sq_1", text="t", scope="per_paper")],
        {P1: "t"},
        [Task(task_id=f"{P1}.sq_1", paper_id=P1, sub_question_id="sq_1", question="t")],
        [FINDINGS["a"]],
    )
    assert llm.requests[0]["findings"] == [{"finding_id": "a", "paper_id": P1, "sub_question_id": "sq_1", "claim": "Recall is 57.44."}]


def test_synthesis_failure_raises_with_usage():
    with pytest.raises(SynthesisUnavailable) as error:
        Synthesizer(FakeLLM(answer=["nope", "nope"])).synthesize("q", [], {}, [], [FINDINGS["a"]])
    assert error.value.usage.calls == 2


# ---------- 完整流程 ----------


def test_full_run_writes_traceable_answer(tmp_path):
    report, out = run(SynthesisFromFindings(), tmp_path)
    assert len(report.accepted) == 3
    answer = (out / "answer.md").read_text(encoding="utf-8")
    assert "**推断：**" in answer and "What does this paper do?" in answer and "Compare them." in answer
    finding_id = report.merged.supported[0].finding_id
    assert finding_id in answer and "第 3 页" in answer

    findings = json.loads((out / "findings.json").read_text(encoding="utf-8"))
    assert finding_id in findings["used_in_answer"] and findings["verdicts"][finding_id]["status"] == "supported"
    trace = (out / "trace.jsonl").read_text(encoding="utf-8")
    assert finding_id in trace
    for name in ("plan.json", "config_snapshot.json", "evidence_report.md", "needs_review.md", "run_metrics.json"):
        assert (out / name).exists()
    assert (out / "papers" / P1 / "result.json").exists() and (out / "papers" / P2 / "result.json").exists()


def test_metrics_add_up(tmp_path):
    report, out = run(SynthesisFromFindings(), tmp_path)
    metrics = json.loads((out / "run_metrics.json").read_text(encoding="utf-8"))
    assert metrics["total"]["calls"] == report.total_usage.calls
    assert metrics["total"]["calls"] == sum(item["calls"] for item in metrics["phases"].values())
    assert metrics["statements"] == {"total": 3, "accepted": 3, "removed_by_layer": {}}


def test_papers_run_in_parallel_with_isolated_results(tmp_path):
    llm = SynthesisFromFindings(delay=0.02)
    report, _ = run(llm, tmp_path)
    assert llm.peak >= 2
    assert {item.paper_id for item in report.results[P1].findings.values()} == {P1}
    assert {item.paper_id for item in report.results[P2].findings.values()} == {P2}


def test_parallel_limit_is_respected(tmp_path):
    llm = SynthesisFromFindings(delay=0.02)
    run(llm, tmp_path, config=ResearchConfig(use_review=False, max_parallel_papers=1, max_followup_rounds=0))
    assert llm.peak == 1


def test_review_runs_inside_paper_loops(tmp_path):
    llm = SynthesisFromFindings()
    report, _ = run(llm, tmp_path, config=ResearchConfig(use_review=True, max_followup_rounds=0))
    assert llm.calls.count("review") == 2
    assert all(item.reviews == 1 for item in report.results.values())


def test_rejected_statement_goes_to_needs_review_not_answer(tmp_path):
    def reject_inference(request):
        return {"status": "unsupported" if request["kind"] == "inference" else "supported", "reason": "too broad"}

    report, out = run(SynthesisFromFindings(validate=reject_inference), tmp_path)
    assert len(report.accepted) == 2
    answer = (out / "answer.md").read_text(encoding="utf-8")
    review = (out / "needs_review.md").read_text(encoding="utf-8")
    assert "两篇论文的方法侧重不同" not in answer and "1 句回答未通过校验" in answer
    assert "两篇论文的方法侧重不同" in review and "too broad" in review


def test_unused_findings_are_reported(tmp_path):
    class DropsSecondPaper(SynthesisFromFindings):
        def chat(self, messages, **kwargs):
            if messages[0]["content"] == answer_module.SYSTEM_PROMPT:
                first = json.loads(messages[1]["content"])["findings"][0]
                return response(
                    {"statements": [{"text": f"{first['paper_id']} 提升了结果。", "kind": "fact", "finding_ids": [first["finding_id"]], "sub_question_id": "sq_1"}]}
                )
            return super().chat(messages, **kwargs)

    _, out = run(DropsSecondPaper(), tmp_path)
    assert "1 条已核验结论没有写进回答" in (out / "answer.md").read_text(encoding="utf-8")
    assert json.loads((out / "run_metrics.json").read_text(encoding="utf-8"))["findings"]["unused_in_answer"] == 1


def test_not_found_is_reported_and_not_stated_as_fact(tmp_path):
    report, out = run(SynthesisFromFindings(not_found_papers=(P2,)), tmp_path)
    assert report.merged.task_status[f"{P2}.sq_1"] == TaskStatus.NOT_FOUND
    answer = (out / "answer.md").read_text(encoding="utf-8")
    assert "## 未找到" in answer and f"{P2}.sq_1" in answer


def test_no_supported_findings_answers_without_calling_synthesis(tmp_path):
    llm = SynthesisFromFindings(not_found_papers=(P1, P2))
    report, out = run(llm, tmp_path)
    assert "synthesize" not in llm.calls and report.checked == []
    assert "无法回答" in (out / "answer.md").read_text(encoding="utf-8")


def test_synthesis_failure_keeps_evidence(tmp_path):
    llm = FakeLLM(answer=[RETRYABLE])
    report, out = run(llm, tmp_path)
    assert report.answer_error and "综合回答失败" in report.answer_error
    assert "综合回答失败" in (out / "answer.md").read_text(encoding="utf-8")
    assert "improves results" in (out / "evidence_report.md").read_text(encoding="utf-8")


def test_all_statements_rejected_is_flagged(tmp_path):
    report, _ = run(SynthesisFromFindings(validate=lambda request: {"status": "unsupported", "reason": "no"}), tmp_path)
    assert report.accepted == [] and "没有通过校验" in report.answer_error


OFF_TOPIC = {"status": "off_topic", "reason": "other dataset"}


def test_all_statements_off_topic_is_a_refusal_not_a_failure(tmp_path):
    """回归：问医学数据集时，回答在医学小标题下列出了 Twitter 上的结果。"""
    report, out = run(SynthesisFromFindings(validate=lambda request: OFF_TOPIC), tmp_path)
    answer = (out / "answer.md").read_text(encoding="utf-8")
    assert report.accepted == [] and report.answer_error is None
    assert "这批论文无法回答该问题：找到的内容都与问题的条件不符" in answer
    assert "与问题不符，已移除" in answer and "未通过校验，已移除" not in answer
    assert "other dataset" in (out / "needs_review.md").read_text(encoding="utf-8")
    assert build_metrics(report)["statements"]["removed_by_layer"] == {"relevance": len(report.checked)}


NOT_ANSWERED = {"answers": False, "reason": "these describe methods only"}


def test_statements_that_do_not_answer_together_become_a_refusal(tmp_path):
    """回归：问法律文档上的准确率时，几句讲方法的句子通过了逐句校验，回答因此没有拒答。"""
    llm = SynthesisFromFindings(check_answer=lambda request: NOT_ANSWERED)
    report, out = run(llm, tmp_path)
    answer = (out / "answer.md").read_text(encoding="utf-8")
    assert report.accepted == [] and report.answer_error is None and report.checked
    assert "这批论文无法回答该问题：找到的内容都与问题的条件不符" in answer
    assert "提升了结果" not in answer
    assert "answer_check: these describe methods only" in (out / "needs_review.md").read_text(encoding="utf-8")
    assert all(item.off_topic for item in report.checked)


def test_answer_check_only_sees_question_and_accepted_statements(tmp_path):
    seen = []

    def capture(request):
        seen.append(request)
        return {"answers": True, "reason": "ok"}

    verdicts = iter([{"status": "unsupported", "reason": "no"}] + [{"status": "supported", "reason": "ok"}] * 10)
    lock = threading.Lock()

    def next_verdict(request):
        with lock:
            return next(verdicts)

    report, _ = run(SynthesisFromFindings(validate=next_verdict, check_answer=capture), tmp_path)
    assert len(seen) == 1 and seen[0]["question"] == "How do these papers work?"
    assert sorted(seen[0]["statements"]) == sorted(item.statement.text for item in report.accepted)
    assert len(report.checked) > len(report.accepted)


def test_refusal_keeps_earlier_rejections_and_is_not_a_failure(tmp_path):
    verdicts = iter([{"status": "unsupported", "reason": "no"}] + [{"status": "supported", "reason": "ok"}] * 10)
    lock = threading.Lock()

    def next_verdict(request):
        with lock:
            return next(verdicts)

    report, _ = run(SynthesisFromFindings(validate=next_verdict, check_answer=lambda request: NOT_ANSWERED), tmp_path)
    assert report.accepted == [] and report.answer_error is None
    assert sum(item.layer == "llm_judge" for item in report.checked) == 1


def test_answer_check_is_not_called_without_accepted_statements(tmp_path):
    llm = SynthesisFromFindings(validate=lambda request: OFF_TOPIC)
    run(llm, tmp_path)
    assert "check_answer" not in llm.calls


def test_answer_check_failure_keeps_the_answer_and_says_so(tmp_path):
    def fail(request):
        raise RETRYABLE

    report, out = run(SynthesisFromFindings(check_answer=fail), tmp_path)
    assert report.accepted and report.answer_check_skipped and report.answer_error is None
    assert "回答整体检查因模型不可用而跳过" in (out / "answer.md").read_text(encoding="utf-8")
    assert build_metrics(report)["answer_check_skipped"] is True


def test_insufficient_balance_in_answer_check_stops_the_run(tmp_path):
    def fail(request):
        raise INSUFFICIENT_BALANCE

    with pytest.raises(openai.APIStatusError):
        run(SynthesisFromFindings(check_answer=fail), tmp_path)


def test_answer_check_cost_is_counted(tmp_path):
    report, _ = run(SynthesisFromFindings(), tmp_path)
    metrics = build_metrics(report)
    assert metrics["phases"]["check_answer"]["calls"] == 1
    assert metrics["total"]["calls"] == sum(item["calls"] for item in metrics["phases"].values())


def test_repaired_conclusion_reaches_the_answer_and_is_reported(tmp_path):
    """回归：“哪种最合适”的结论被判为部分支持后直接消失，回答没有给出结论。"""
    conclusion = "paper_001 最合适，因为它提升了结果。"

    class WithConclusion(SynthesisFromFindings):
        def chat(self, messages, **kwargs):
            if messages[0]["content"] == answer_module.SYSTEM_PROMPT:
                findings = json.loads(messages[1]["content"])["findings"]
                ids = [item["finding_id"] for item in findings]
                self.answer = {
                    "statements": [{"text": "paper_001 有夸大的结论，并且说得过头了。", "kind": "inference", "finding_ids": ids, "sub_question_id": "sq_2"}]
                }
                self.calls.append("synthesize")
                self.ids = ids
                return response(self.answer)
            return super().chat(messages, **kwargs)

    def judge(request):
        return SUPPORTED if request["statement"] == conclusion else {"status": "partial", "reason": "overclaims"}

    llm = WithConclusion(validate=judge)
    llm.repair = lambda request: {"text": conclusion, "finding_ids": llm.ids}
    report, out = run(llm, tmp_path)
    answer = (out / "answer.md").read_text(encoding="utf-8")
    review = (out / "needs_review.md").read_text(encoding="utf-8")
    assert conclusion in answer and "夸大" not in answer
    assert "1 句推断改写后才通过校验" in answer
    assert "改写前：paper_001 有夸大的结论，并且说得过头了。" in review
    metrics = build_metrics(report)
    assert metrics["repaired_statements"] == 1 and metrics["phases"]["repair"]["calls"] >= 2
    assert metrics["total"]["calls"] == sum(item["calls"] for item in metrics["phases"].values())


def test_insufficient_balance_in_repair_stops_the_run(tmp_path):
    class Inference(SynthesisFromFindings):
        def chat(self, messages, **kwargs):
            if messages[0]["content"] == answer_module.SYSTEM_PROMPT:
                ids = [item["finding_id"] for item in json.loads(messages[1]["content"])["findings"]]
                return response({"statements": [{"text": "paper_001 和 paper_002 不同。", "kind": "inference", "finding_ids": ids, "sub_question_id": "sq_2"}]})
            return super().chat(messages, **kwargs)

    def fail(request):
        raise INSUFFICIENT_BALANCE

    with pytest.raises(openai.APIStatusError):
        run(Inference(validate=lambda request: PARTIAL, repair=fail), tmp_path)


def test_off_topic_and_unsupported_together_are_flagged_as_failure(tmp_path):
    verdicts = iter([OFF_TOPIC] + [{"status": "unsupported", "reason": "no"}] * 10)
    lock = threading.Lock()

    def next_verdict(request):
        with lock:
            return next(verdicts)

    report, out = run(SynthesisFromFindings(validate=next_verdict), tmp_path)
    assert report.accepted == [] and "没有通过校验" in report.answer_error
    assert "这批论文无法回答" not in (out / "answer.md").read_text(encoding="utf-8")


def test_some_off_topic_statements_leave_the_rest_of_the_answer(tmp_path):
    verdicts = iter([OFF_TOPIC] + [{"status": "supported", "reason": "ok"}] * 10)
    lock = threading.Lock()

    def next_verdict(request):
        with lock:
            return next(verdicts)

    report, out = run(SynthesisFromFindings(validate=next_verdict), tmp_path)
    answer = (out / "answer.md").read_text(encoding="utf-8")
    assert report.accepted and report.answer_error is None
    assert "这批论文无法回答" not in answer and "1 句回答与问题不符，已移除" in answer


def test_one_paper_crash_does_not_stop_others(tmp_path):
    class CrashingLLM(SynthesisFromFindings):
        def _loop_turn(self, messages):
            if P2 in messages[1]["content"]:
                raise ValueError("unexpected")
            return super()._loop_turn(messages)

    report, _ = run(CrashingLLM(), tmp_path)
    assert report.results[P2].stop_reason == "error: ValueError"
    assert report.merged.task_status[f"{P2}.sq_1"] == TaskStatus.INCOMPLETE
    assert report.results[P1].stop_reason == "completed" and len(report.accepted) == 1
    assert "error: ValueError" in (tmp_path / "run" / "needs_review.md").read_text(encoding="utf-8")


def test_auth_error_is_not_swallowed(tmp_path):
    error = openai.AuthenticationError("bad key", response=httpx.Response(401, request=httpx.Request("POST", "https://example.test")), body=None)

    class AuthFail(SynthesisFromFindings):
        def _loop_turn(self, messages):
            raise error

    with pytest.raises(openai.AuthenticationError):
        run(AuthFail(), tmp_path)


def test_plan_failure_stops_before_any_paper(tmp_path):
    llm = FakeLLM(plan=["bad", "bad"])
    with pytest.raises(PlanningError):
        run(llm, tmp_path)
    assert llm.calls == ["plan", "plan"]


def test_existing_output_is_not_overwritten(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "answer.md").write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run(FakeLLM(), tmp_path)
    assert (tmp_path / "run" / "answer.md").read_text(encoding="utf-8") == "old"


def test_no_papers_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        run_research("q", [], {}, FakeLLM(), tmp_path / "run")


def test_ingest_failure_is_reported(tmp_path):
    _, out = run(SynthesisFromFindings(), tmp_path, ingest_failures={"broken.pdf": "no text layer"})
    assert "broken.pdf" in (out / "answer.md").read_text(encoding="utf-8")
    assert "no text layer" in (out / "needs_review.md").read_text(encoding="utf-8")


# ---------- 追溯检查 ----------


def load_traceability():
    path = Path(__file__).resolve().parents[1] / "eval" / "check_traceability.py"
    spec = importlib.util.spec_from_file_location("check_traceability", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def traced_run(tmp_path):
    report, out = run(SynthesisFromFindings(), tmp_path)
    chunks = {chunk.chunk_id: chunk.text for paper in PAPERS for chunk in paper.chunks}
    return report, out, chunks


def tamper(path, old, new):
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new), encoding="utf-8")


def test_traceability_passes_on_real_output(traced_run):
    _, out, chunks = traced_run
    statements, citations, problems = load_traceability().check_run(out, chunks)
    assert statements == 3 and citations == 4 and problems == []


@pytest.mark.parametrize(
    "change, expected",
    [
        (lambda f, out: tamper(out / "answer.md", f, "f_missing_00000000"), "不在 findings.json"),
        (lambda f, out: tamper(out / "answer.md", "第 3 页", "第 9 页"), "页码"),
        (lambda f, out: tamper(out / "answer.md", f"{P1} 第 3 页 `{f}`", f"{P2} 第 3 页 `{f}`"), "论文"),
        (lambda f, out: tamper(out / "findings.json", '"status": "supported"', '"status": "partial"'), "supported"),
        (lambda f, out: tamper(out / "trace.jsonl", f, "f_other_00000000"), "保存记录"),
        (lambda f, out: tamper(out / "findings.json", QUOTE[P1], "a quote that is not in the chunk"), "原文引用"),
    ],
)
def test_traceability_detects_broken_links(traced_run, change, expected):
    report, out, chunks = traced_run
    finding_id = next(item.finding_id for item in report.merged.supported if item.paper_id == P1)
    change(finding_id, out)
    _, _, problems = load_traceability().check_run(out, chunks)
    assert any(expected in item for item in problems), problems


# ---------- 回答审查和补查 ----------

SQ1 = SubQuestion(id="sq_1", text="t", scope="per_paper")
GAP_P2 = {"paper_id": P2, "sub_question_id": "sq_1", "search_for": "What else does this paper do?"}


class ReviewingLLM(SynthesisFromFindings):
    """回答审查按顺序返回结果。补查任务的循环按任务 ID 生成新结论。"""

    def __init__(self, reviews, new_finding=True, **kwargs):
        super().__init__(**kwargs)
        self.reviews = list(reviews)
        self.new_finding = new_finding
        self.followup_tools = 0

    def chat(self, messages, **kwargs):
        if messages[0]["content"] == answer_review_module.SYSTEM_PROMPT:
            self.calls.append("review_answer")
            return response(self._next(self.reviews))
        return super().chat(messages, **kwargs)

    def _loop_turn(self, messages):
        user = messages[1]["content"]
        if ".f" not in user:
            return super()._loop_turn(messages)
        paper_id = P1 if P1 in user else P2
        task_id = next(word for word in user.replace(":", " ").split() if ".f" in word)
        outputs = [json.loads(item["content"]) for item in messages if item["role"] == "tool"]
        if not self.new_finding:
            steps = [("search_papers", {"task_id": task_id, "query": "more"}), ("mark_not_found", {"task_id": task_id, "reason": "Nothing more."})]
        else:
            saved = [item["finding_id"] for item in outputs if "next" in item]
            steps = [
                ("search_papers", {"task_id": task_id, "query": "more"}),
                ("save_finding", {"task_id": task_id, "claim": f"The method also helps in {task_id}.", "quote": QUOTE[paper_id], "chunk_ids": [f"{paper_id}_c0001"]}),
                ("verify_claim", {"finding_id": saved[-1] if saved else "none"}),
            ]
        if len(outputs) >= len(steps):
            return response("Done.")
        name, args = steps[len(outputs)]
        self.followup_tools += 1
        call = ToolCall(id=f"{task_id}_{len(outputs)}", name=name, raw_arguments=json.dumps(args), arguments=args)
        return LLMResponse(content=None, reasoning_content=None, tool_calls=[call], usage=Usage(prompt_tokens=10, completion_tokens=2, calls=1))


FOLLOWUP = ResearchConfig(use_review=False)


def test_no_gap_goes_straight_to_validation(tmp_path):
    llm = ReviewingLLM([{"gaps": []}])
    report, _ = run(llm, tmp_path, config=FOLLOWUP)
    assert llm.calls.count("review_answer") == 1 and llm.calls.count("synthesize") == 1
    assert report.followup_rounds == 0 and report.answer_reviews == 1


def test_gap_adds_task_only_for_that_paper_and_resynthesizes(tmp_path):
    llm = ReviewingLLM([{"gaps": [GAP_P2]}, {"gaps": []}])
    report, out = run(llm, tmp_path, config=FOLLOWUP)
    assert report.followup_rounds == 1 and llm.calls.count("synthesize") == 2
    assert len(report.results[P1].findings) == 1
    assert {item.task_id for item in report.results[P2].findings.values()} == {f"{P2}.sq_1", f"{P2}.sq_1.f1_1"}
    assert report.results[P2].task_status[f"{P2}.sq_1"] == TaskStatus.COMPLETED
    assert report.results[P2].task_status[f"{P2}.sq_1.f1_1"] == TaskStatus.COMPLETED
    assert "The method also helps" in (out / "evidence_report.md").read_text(encoding="utf-8")
    assert any(task["task_id"].endswith(".f1_1") for task in json.loads((out / "plan.json").read_text(encoding="utf-8"))["tasks"])
    metrics = json.loads((out / "run_metrics.json").read_text(encoding="utf-8"))
    assert metrics["answer_review"]["followup_tasks"] == 1
    assert metrics["total"]["calls"] == report.total_usage.calls


def test_followup_rounds_are_limited(tmp_path):
    llm = ReviewingLLM([{"gaps": [GAP_P2]}, {"gaps": [GAP_P2]}, {"gaps": [GAP_P2]}])
    report, _ = run(llm, tmp_path, config=FOLLOWUP)
    assert report.followup_rounds == 2 and llm.calls.count("review_answer") == 2
    assert llm.calls.count("synthesize") == 3


def test_followup_without_new_findings_stops_without_resynthesis(tmp_path):
    llm = ReviewingLLM([{"gaps": [GAP_P2]}, {"gaps": [GAP_P2]}], new_finding=False)
    report, _ = run(llm, tmp_path, config=FOLLOWUP)
    assert llm.calls.count("synthesize") == 1 and llm.calls.count("review_answer") == 1
    assert report.results[P2].task_status[f"{P2}.sq_1.f1_1"] == TaskStatus.NOT_FOUND
    assert len(report.accepted) == 3


def test_answer_review_failure_keeps_answer(tmp_path):
    llm = ReviewingLLM([RETRYABLE])
    report, out = run(llm, tmp_path, config=FOLLOWUP)
    assert report.answer_reviews_skipped == 1 and len(report.accepted) == 3
    assert "回答覆盖度审查因模型不可用而跳过" in (out / "answer.md").read_text(encoding="utf-8")


def test_resynthesis_failure_keeps_previous_answer(tmp_path):
    class FailSecondSynthesis(ReviewingLLM):
        seen = 0

        def chat(self, messages, **kwargs):
            if messages[0]["content"] == answer_module.SYSTEM_PROMPT:
                self.seen += 1
                if self.seen > 1:
                    raise RETRYABLE
            return super().chat(messages, **kwargs)

    report, _ = run(FailSecondSynthesis([{"gaps": [GAP_P2]}]), tmp_path, config=FOLLOWUP)
    assert report.answer_error is None and len(report.accepted) == 3


def test_paper_out_of_budget_gets_no_followup(tmp_path):
    llm = ReviewingLLM([{"gaps": [GAP_P2]}])
    config = ResearchConfig(use_review=False, loop=LoopConfig(max_turns=4))
    report, _ = run(llm, tmp_path, config=config)
    assert report.followup_rounds == 0 and llm.followup_tools == 0


def test_followup_shares_the_paper_budget():
    spent = paper_result(P1, [], [])
    remaining = remaining_loop_config(LoopConfig(max_turns=10, max_cost_usd=0.1), spent)
    assert remaining.max_turns == 9 and remaining.max_cost_usd == 0.1
    assert has_budget(LoopConfig(max_turns=2), spent) and not has_budget(LoopConfig(max_turns=1), spent)


def test_combine_keeps_stop_reason_of_failed_followup():
    first = paper_result(P1, [finding("a")], [verdict("a", VerdictStatus.SUPPORTED)])
    second = paper_result(P1, [finding("b")], [verdict("b", VerdictStatus.SUPPORTED)])
    combined = combine_results(first, second)
    assert set(combined.findings) == {"a", "b"} and combined.turns == 2 and combined.stop_reason == "completed"
    failed = PaperRunResult(P1, {}, {}, {}, [], {}, Usage(), 0, "cost_limit")
    assert combine_results(first, failed).stop_reason == "cost_limit"


@pytest.mark.parametrize(
    "bad",
    [
        {"paper_id": "paper_999", "sub_question_id": "sq_1", "search_for": "x"},
        {"paper_id": P1, "sub_question_id": "sq_9", "search_for": "x"},
        {"paper_id": P1, "sub_question_id": "sq_1", "search_for": "  "},
    ],
)
def test_invalid_answer_gaps_are_discarded(bad):
    llm = ReviewingLLM([{"gaps": [bad]}])
    result = AnswerReviewer(llm).review("q", [SQ1], {P1: "t"}, [], {}, set())
    assert result.gaps == [] and result.discarded == 1


def test_too_many_answer_gaps_are_capped():
    gaps = [{"paper_id": P1, "sub_question_id": "sq_1", "search_for": f"q{i}"} for i in range(6)]
    result = AnswerReviewer(ReviewingLLM([{"gaps": gaps}])).review("q", [SQ1], {P1: "t"}, [], {}, set())
    assert len(result.gaps) == 4 and result.discarded == 2


def test_answer_review_unavailable_raises():
    with pytest.raises(AnswerReviewUnavailable):
        AnswerReviewer(ReviewingLLM([RETRYABLE])).review("q", [SQ1], {P1: "t"}, [], {}, set())


def test_coverage_table_counts_statements_and_not_found():
    table = coverage_table([P1, P2], [SQ1, SubQuestion(id="sq_2", text="c", scope="cross_paper")], [statement()], {"a": P1}, {f"{P2}.sq_1"})
    assert table == [
        {"paper_id": P1, "sub_question_id": "sq_1", "statements": 1, "searched_not_found": False},
        {"paper_id": P2, "sub_question_id": "sq_1", "statements": 0, "searched_not_found": True},
    ]


def test_followup_tasks_belong_to_the_original_sub_question():
    tasks = make_followup_tasks([AnswerGap(P1, "sq_1", "more")], 2)
    assert tasks[0].task_id == f"{P1}.sq_1.f2_1" and tasks[0].sub_question_id == "sq_1" and tasks[0].question == "more"


# ---------- 余额不足等错误 ----------

INSUFFICIENT_BALANCE = openai.APIStatusError(
    "Insufficient Balance", response=httpx.Response(402, request=httpx.Request("POST", "https://example.test")), body=None
)


def test_insufficient_balance_stops_the_run_in_paper_loop(tmp_path):
    """回归：余额耗尽时曾被当成单篇失败，回答还写着论文无法回答。"""

    class NoBalance(SynthesisFromFindings):
        def _loop_turn(self, messages):
            raise INSUFFICIENT_BALANCE

    with pytest.raises(openai.APIStatusError):
        run(NoBalance(), tmp_path)


def test_insufficient_balance_is_not_treated_as_judge_or_review_unavailable():
    class NoBalance:
        def chat(self, messages, **kwargs):
            raise INSUFFICIENT_BALANCE

    with pytest.raises(openai.APIStatusError):
        Judge(NoBalance()).judge("c", "q", "ctx")
    with pytest.raises(openai.APIStatusError):
        Reviewer(NoBalance(), retrievers()[P1]).review([], {}, {}, {}, [])
    with pytest.raises(openai.APIStatusError):
        validate(NoBalance(), [statement()], [FINDINGS["a"]])


def test_failed_run_does_not_claim_the_papers_cannot_answer(tmp_path):
    class Crashing(SynthesisFromFindings):
        def _loop_turn(self, messages):
            raise ValueError("unexpected")

    _, out = run(Crashing(), tmp_path)
    answer = (out / "answer.md").read_text(encoding="utf-8")
    assert "这批论文无法回答" not in answer and "本次运行没有完成" in answer
