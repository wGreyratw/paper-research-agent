import openai
import httpx
import pytest

from deep_research_agent.agent.models import VerdictStatus
from deep_research_agent.llm.client import LLMResponse, Usage
from deep_research_agent.verify import (
    Judge,
    JudgeUnavailable,
    build_evidence_context,
    check_negation,
    check_numbers,
    extract_numbers,
    quote_in_text,
    run_hard_checks,
)


class FakeLLM:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return LLMResponse(content=output, reasoning_content=None, usage=Usage(prompt_tokens=10, completion_tokens=2, calls=1))


TEXT = (
    "We use the Twitter-GMNER dataset. Our model achieves an F1 score of 68.62 % on it. "
    "It outperforms the baseline by 2.74 %. The method does not use object detection. Results follow."
)


@pytest.mark.parametrize(
    "quote",
    ["achieves an F1 score of 68.62 %", "ACHIEVES AN F1 SCORE", "the  Twitter–GMNER   dataset", "Twitter-GMNER­ dataset"],
)
def test_quote_matching_ignores_typography(quote):
    assert quote_in_text(quote, TEXT)


@pytest.mark.parametrize("quote", ["achieves an F1 score of 99.00 %", "", "   "])
def test_quote_matching_rejects_changed_or_empty_text(quote):
    assert not quote_in_text(quote, TEXT)


def test_numbers_ignore_letters_and_handle_formatting():
    assert extract_numbers("F1 is 68.62 % on Top5 with 11,782 items") == {"68.62", "11782"}
    assert extract_numbers("85.0 and 85") == {"85"}


def test_numbers_inside_names_are_ignored():
    """回归：Stage-1 里的 1 曾被当成数字，导致正确结论被拒。"""
    assert extract_numbers("The Stage-1 module on Twitter-2015 and GPT-4") == set()
    assert check_numbers("The Stage-1 approach can be replaced.", "This approach can be replaced.") is None
    assert extract_numbers("between 10-20 samples") == {"10", "20"}


def test_check_numbers():
    assert check_numbers("F1 is 68.62.", TEXT) is None
    assert check_numbers("F1 is 99.9.", TEXT).reason.startswith("Numbers")


def test_negation_only_fails_when_evidence_has_none():
    assert check_negation("The model does not use a detector.", "The method does not use object detection.") is None
    assert check_negation("The model does not use a dataset.", "We use the dataset.") is not None
    assert check_negation("The model uses a dataset.", "We use the dataset.") is None


def test_context_is_quote_sentence_with_neighbors():
    context = build_evidence_context("outperforms the baseline", TEXT)
    assert "68.62" in context and "does not use" in context
    assert "Twitter-GMNER dataset" not in context
    assert "Results follow" not in context


def test_numbers_elsewhere_in_chunk_do_not_count_as_evidence():
    """数字要出现在引用附近；同一 chunk 其他位置碰巧有这个数字不算。"""
    long_text = "The learning rate is 68.62 here. A. B. C. D. Another fact here. Next sentence one. Next sentence two. We use the Twitter-GMNER dataset for evaluation."
    assert run_hard_checks("The dataset has 68.62 samples.", "We use the Twitter-GMNER dataset", long_text) is not None


def test_run_hard_checks_passes_and_fails():
    assert run_hard_checks("F1 is 68.62.", "achieves an F1 score of 68.62 %", TEXT) is None
    assert "does not appear" in run_hard_checks("x", "not in the text at all", TEXT).reason
    assert "Numbers" in run_hard_checks("F1 is 70.", "achieves an F1 score of 68.62 %", TEXT).reason


def test_judge_supported_uses_json_and_thinking():
    llm = FakeLLM('{"status": "supported", "reason": "ok", "multiple_facts": false}')
    result = Judge(llm).judge("claim", "quote", "context")
    assert result.status == VerdictStatus.SUPPORTED
    assert result.usage.calls == 1
    assert llm.calls[0]["json_mode"] is True and llm.calls[0]["thinking"] is True
    assert "tools" not in llm.calls[0]


def test_judge_sees_only_claim_and_evidence():
    llm = FakeLLM('{"status": "unsupported", "reason": "no"}')
    Judge(llm).judge("the claim", "the quote", "the context")
    messages = llm.calls[0]["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "the claim" in messages[1]["content"] and "the context" in messages[1]["content"]


def test_multiple_facts_is_recorded_but_does_not_downgrade():
    """回归：降级曾让模型为了拆分结论而丢掉正确内容。"""
    llm = FakeLLM('{"status": "supported", "reason": "ok", "multiple_facts": true}')
    result = Judge(llm).judge("a and b", "q", "c")
    assert result.status == VerdictStatus.SUPPORTED
    assert result.multiple_facts is True


def test_judge_receives_section_for_resolving_references():
    llm = FakeLLM('{"status": "supported", "reason": "ok"}')
    Judge(llm).judge("c", "q", "this module works", "Methodology > MNER Module")
    assert "MNER Module" in llm.calls[0]["messages"][1]["content"]


def test_invalid_output_retries_and_sums_usage():
    llm = FakeLLM("not json", '{"status": "partial", "reason": "some"}')
    result = Judge(llm).judge("c", "q", "x")
    assert result.status == VerdictStatus.PARTIAL
    assert result.usage.calls == 2
    assert len(llm.calls) == 2


def test_invalid_output_twice_is_unavailable():
    with pytest.raises(JudgeUnavailable):
        Judge(FakeLLM("not json", '{"status": "maybe", "reason": "x"}')).judge("c", "q", "x")


def test_api_error_is_unavailable():
    request = httpx.Request("POST", "https://example.test")
    error = openai.APITimeoutError(request=request)
    with pytest.raises(JudgeUnavailable):
        Judge(FakeLLM(error)).judge("c", "q", "x")
