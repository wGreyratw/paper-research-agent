import json

import pytest

from deep_research_agent.agent.models import VerdictStatus
from deep_research_agent.llm.client import Usage
from deep_research_agent.observe import Pricing, TraceWriter, estimate_cost


def test_cost_uses_cache_split():
    usage = Usage(prompt_tokens=1_000_000, cache_hit_tokens=800_000, cache_miss_tokens=200_000, completion_tokens=100_000)
    pricing = Pricing(input_cache_hit=0.01, input_cache_miss=1.0, output=2.0)
    assert estimate_cost(usage, pricing) == pytest.approx(0.008 + 0.2 + 0.2)


def test_cost_without_cache_fields_counts_all_as_miss():
    usage = Usage(prompt_tokens=1_000_000, completion_tokens=0)
    assert estimate_cost(usage, Pricing(0.01, 1.0, 2.0)) == pytest.approx(1.0)


def test_trace_serializes_and_appends(tmp_path):
    path = tmp_path / "nested" / "trace.jsonl"
    trace = TraceWriter(path)
    trace.record("llm", usage=Usage(calls=1), status=VerdictStatus.SUPPORTED, items={1})
    trace.record("other")
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["usage"]["calls"] == 1
    assert lines[0]["status"] == "supported" and lines[0]["items"] == [1]
    assert lines[1]["step"] == 2
