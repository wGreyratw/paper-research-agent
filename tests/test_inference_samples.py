"""检查推断样本的格式。样本要能到达判定模型，否则测不到判定规则。不调用真实 LLM。"""

import importlib.util
import json
from pathlib import Path

import pytest

from deep_research_agent.agent.models import Finding
from deep_research_agent.synthesis.answer import Statement
from deep_research_agent.synthesis.validate import check_statement

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = json.loads((ROOT / "eval" / "inference_samples.json").read_text(encoding="utf-8"))["samples"]
spec = importlib.util.spec_from_file_location("inference_stability", ROOT / "eval" / "inference_stability.py")
stability = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stability)


def test_samples_cover_both_labels():
    assert len({item["id"] for item in SAMPLES}) == len(SAMPLES)
    assert {item["expected"] for item in SAMPLES} == {"good", "bad"}


@pytest.mark.parametrize("sample", SAMPLES, ids=lambda item: item["id"])
def test_sample_passes_code_checks_and_reaches_the_judge(sample):
    findings = {item["finding_id"]: Finding(**item) for item in sample["findings"]}
    statement = Statement(text=sample["text"], kind="inference", finding_ids=list(findings), sub_question_id="sq")
    assert check_statement(statement, findings) is None


def test_summary_counts_passes_and_unstable_statements():
    rows = [
        {"expected": "good", "verdicts": ["supported", "supported", "supported"]},
        {"expected": "bad", "verdicts": ["partial", "supported", "partial"]},
        {"expected": None, "verdicts": ["partial", "partial", "unsupported"]},
    ]
    summary = stability.summarize(rows)
    assert summary["good"] == {"statements": 1, "judgements": 3, "passed": 3, "unstable_statements": 0}
    assert summary["bad"]["passed"] == 1 and summary["bad"]["unstable_statements"] == 1
    # partial 和 unsupported 都算没通过，结果一致，不算波动
    assert summary["real"]["passed"] == 0 and summary["real"]["unstable_statements"] == 0
