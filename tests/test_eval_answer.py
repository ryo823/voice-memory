"""Guards for scripts/eval_answer.py: stratified selection, refusal detection and the faithfulness tally (no model needed)."""
import importlib.util
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytest.importorskip("janome")
_spec = importlib.util.spec_from_file_location("eval_answer", ROOT / "scripts" / "eval_answer.py")
ea = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ea)


def test_select_targets_matches_quota_and_is_deterministic():
    queries = [{"id": f"{c}{i}", "category": c} for c in ea.QUOTA for i in range(12)]
    a, b = ea.select_targets(queries), ea.select_targets(list(reversed(queries)))
    assert Counter(q["category"] for q in a) == ea.QUOTA
    assert [q["id"] for q in a] == [q["id"] for q in b]
    assert len(a) == 30


def test_select_targets_rejects_short_category():
    with pytest.raises(ValueError):
        ea.select_targets([{"id": "x", "category": "no_match"}])


@pytest.mark.parametrize("text,expected", [
    (ea.REFUSAL, True), ("該当するメモリは見つかりませんでした。", True), ("『該当するメモリは見つかりませんでした』", True),
    ("該当するメモリは見つかりませんでした。ただし山田さんの結婚式の記録があります", False), ("運動会は十月です", False)])
def test_is_refusal(text, expected):
    assert ea.is_refusal(text) is expected


def item(i, cat, r3=False):
    return {"id": i, "category": cat, "r3_rejected": r3}


def test_aggregate_separates_conditions_and_no_match_behaviour():
    items = [item("a", "exact"), item("b", "no_match", r3=True), item("c", "no_match"), item("d", "no_match")]
    answers = {"a": {"D": "答え"}, "b": {"D": "作り話"}, "c": {"D": ea.REFUSAL}, "d": {"D": "作り話2"}}
    g = lambda x: {"D": {"grade": x, "reason": ""}}
    grades = {"a": g("partial"), "b": g("fabricated"), "c": g("faithful"), "d": g("fabricated")}
    res = ea.aggregate(items, answers, grades)
    assert res["conditions"]["D"]["counts"] == {"faithful": 1, "partial": 1, "fabricated": 2}
    # D+R3: b is rejected by R3 (fixed refusal, faithful), c declined, d answered and fabricated
    assert res["conditions"]["D+R3"]["counts"] == {"faithful": 2, "partial": 0, "fabricated": 1}
    assert res["no_match"]["D"] == {"n": 3, "declined": 1, "answered": 2, "answered_ids": ["b", "d"], "answered_fabricated": 2}
    assert res["no_match"]["D+R3"]["declined"] == 2 and res["no_match"]["D+R3"]["answered_ids"] == ["d"]


def test_aggregate_flags_over_refusal_and_bad_grade():
    items = [item("a", "exact"), item("b", "no_match")]
    answers = {"a": {"D": ea.REFUSAL}, "b": {"D": ea.REFUSAL}}
    grades = {"a": {"D": {"grade": "faithful"}}, "b": {"D": {"grade": "faithful"}}}
    assert ea.aggregate(items, answers, grades)["relevant_refused_in_D"] == ["a"]
    grades["a"]["D"]["grade"] = "ok"
    with pytest.raises(ValueError):
        ea.aggregate(items, answers, grades)
