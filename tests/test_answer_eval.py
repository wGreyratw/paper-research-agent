"""测试回答评测的评分规则。不调用真实 LLM。"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("answer_eval", ROOT / "eval" / "answer_eval.py")
answer_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(answer_eval)

GOLD = json.loads((ROOT / "eval" / "answer_questions.json").read_text(encoding="utf-8"))
QUESTION = {
    "id": "q",
    "type": "fact",
    "points": [
        {"id": "a", "paper": "paper_001", "page": 1, "text": "t", "match": [["twitter"], ["2015", "T-15"]]},
        {"id": "b", "paper": "paper_002", "page": 1, "text": "t", "match": [["twitter"]]},
    ],
}


def make_run(tmp_path, statements, name="q_1", error=None):
    run = tmp_path / name
    run.mkdir()
    findings = {
        "f1": {"paper_id": "paper_001", "claim": "Uses Twitter data.", "quote": "x", "page_start": 1},
        "f2": {"paper_id": "paper_002", "claim": "Uses other data.", "quote": "y", "page_start": 2},
    }
    (run / "findings.json").write_text(json.dumps({"findings": findings}), encoding="utf-8")
    lines = [{"event": "plan"}] + [{"event": "validate_statement", **item} for item in statements]
    (run / "trace.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    metrics = {
        "total": {"estimated_cost_usd": 0.1, "calls": 5, "cache_hit_rate": 0.5},
        "wall_seconds": 10.0,
        "task_status": {"completed": 1},
        "answer_error": error,
    }
    (run / "run_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return run


def statement(text, ids=("f1",), kind="fact", accepted=True):
    return {"text": text, "kind": kind, "finding_ids": list(ids), "accepted": accepted, "layer": "llm_judge", "reason": "r"}


def test_point_needs_all_groups_and_any_alternative(tmp_path):
    row = answer_eval.score_run(QUESTION, make_run(tmp_path, [statement("paper_001 用 T-15。")]))
    assert row["covered"] == 1 and row["missed"] == ["b"]


def test_point_uses_cited_finding_claim_as_well(tmp_path):
    # “twitter” 只出现在所引结论的 claim 里，中文句子里没有
    row = answer_eval.score_run(QUESTION, make_run(tmp_path, [statement("使用了 2015 年的数据。")]))
    assert "a" not in row["missed"]


def test_point_must_cite_the_right_paper(tmp_path):
    # 句子说的是 twitter，但引用的是 paper_001，不能算 paper_002 的要点
    row = answer_eval.score_run(QUESTION, make_run(tmp_path, [statement("paper_002 使用 twitter。", ("f1",))]))
    assert "b" in row["missed"]


def test_rejected_statements_do_not_count(tmp_path):
    row = answer_eval.score_run(QUESTION, make_run(tmp_path, [statement("twitter 2015", accepted=False)]))
    assert row["covered"] == 0 and row["statements"] == 0


def test_refusal_means_no_accepted_statement(tmp_path):
    question = {"id": "n", "type": "no_answer", "points": []}
    assert answer_eval.score_run(question, make_run(tmp_path, [], "n_1"))["refused"] is True
    assert answer_eval.score_run(question, make_run(tmp_path, [statement("x")], "n_2"))["refused"] is False


def test_must_not_claim_is_reported(tmp_path):
    question = {"id": "c", "type": "compare", "points": [], "must_not_claim": [{"paper": "paper_002", "text": "bad", "pattern": "paper_002[^。]{0,60}使用\\s*LLM"}]}
    assert answer_eval.score_run(question, make_run(tmp_path, [statement("paper_002 使用 LLM 生成知识。")], "c_1"))["violations"] == ["bad"]
    assert answer_eval.score_run(question, make_run(tmp_path, [statement("paper_002 使用可学习查询。")], "c_2"))["violations"] == []


def test_inference_labeling(tmp_path):
    question = {"id": "i", "type": "inference", "points": [], "requires_inference": True}
    assert answer_eval.score_run(question, make_run(tmp_path, [statement("x")], "i_1"))["inference_labeled"] is False
    assert answer_eval.score_run(question, make_run(tmp_path, [statement("x", kind="inference")], "i_2"))["inference_labeled"] is True


def test_summary_excludes_no_answer_from_coverage(tmp_path):
    answered = answer_eval.score_run(QUESTION, make_run(tmp_path, [statement("twitter 2015")], "q_1"))
    refused = answer_eval.score_run({"id": "n", "type": "no_answer", "points": []}, make_run(tmp_path, [], "n_1"))
    summary = answer_eval.summarize([answered, refused])
    assert summary["points_total"] == 2 and summary["points_covered"] == 1
    assert summary["refusal_rate"] == 1.0 and summary["runs"] == 2


def test_gold_file_is_well_formed():
    ids = [item["id"] for item in GOLD["questions"]]
    assert len(ids) == len(set(ids))
    assert {item["type"] for item in GOLD["questions"]} >= {"fact", "compare", "inference", "no_answer", "field"}
    assert set(GOLD["papers"]) == {"paper_001", "paper_002", "paper_003"}
    for question in GOLD["questions"]:
        if question["type"] == "no_answer":
            assert question["points"] == []
        for point in question["points"]:
            assert point["paper"] in GOLD["papers"] and point["page"] >= 1 and point["match"]


@pytest.mark.parametrize("question", GOLD["questions"], ids=lambda item: item["id"])
def test_gold_patterns_compile(question):
    for point in question["points"]:
        for group in point["match"]:
            for pattern in group:
                re.compile(pattern)
    for rule in question.get("must_not_claim", []):
        re.compile(rule["pattern"])


def test_failed_runs_are_invalid(tmp_path):
    run = make_run(tmp_path, [])
    assert answer_eval.run_is_valid(run) is True
    metrics = json.loads((run / "run_metrics.json").read_text(encoding="utf-8"))
    metrics["papers"] = {"paper_001": {"stop_reason": "error: APIStatusError"}}
    (run / "run_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert answer_eval.run_is_valid(run) is False
    (run / "run_metrics.json").unlink()
    assert answer_eval.run_is_valid(run) is False


def test_set_aside_keeps_the_invalid_run(tmp_path):
    run = make_run(tmp_path, [])
    answer_eval.set_aside(run, tmp_path)
    assert not run.exists()
    assert list((tmp_path / "_invalid").glob("q_1_*"))
