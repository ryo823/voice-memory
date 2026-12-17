"""Guards for scripts/eval_near_miss.py: fixture shape, base fixture untouched, condition check and pipeline logic (no model needed)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytest.importorskip("janome")
_spec = importlib.util.spec_from_file_location("eval_near_miss", ROOT / "scripts" / "eval_near_miss.py")
nm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nm)

EXTRA = json.loads((ROOT / "tests" / "fixtures" / "near_miss_eval.json").read_text(encoding="utf-8"))
BASE = json.loads((ROOT / "tests" / "fixtures" / "search_eval.json").read_text(encoding="utf-8"))
KEYS = {m["key"] for m in BASE["memories"] + EXTRA["memories"]}


def test_base_fixture_is_untouched_and_extra_is_additive():
    assert len(BASE["memories"]) == 120 and len(BASE["queries"]) == 64
    assert not {m["key"] for m in EXTRA["memories"]} & {m["key"] for m in BASE["memories"]}
    assert not {q["id"] for q in EXTRA["queries"]} & {q["id"] for q in BASE["queries"]}
    merged = nm.merged_fixture()
    assert len(merged["memories"]) == 121 and len(merged["queries"]) == 84


def test_near_miss_and_positive_control_are_paired_and_balanced():
    qs = {q["id"]: q for q in EXTRA["queries"]}
    near = [q for q in qs.values() if q["category"] == "near_miss"]
    pos = [q for q in qs.values() if q["category"] == "positive_control"]
    assert len(near) == 10 and len(pos) == 10
    shifts = {}
    for q in near:
        shifts[q["shift"]] = shifts.get(q["shift"], 0) + 1
        assert q["relevant"] == [] and q["near_memory"] in KEYS
        assert qs[q["pair"]]["category"] == "positive_control" and qs[q["pair"]]["pair"] == q["id"]
        assert qs[q["pair"]]["relevant"] == [q["near_memory"]]  # the pair asks the same event with the matching condition
        assert q["query"] != qs[q["pair"]]["query"]
    assert shifts == {"date": 2, "person": 2, "attribute": 2, "state": 2, "place": 2}


@pytest.mark.parametrize("query,text,recorded,expected", [
    ("十二月のピアノの発表会", "発表会は十一月の最終日曜。", "2026-09-16T09:00:00", "date"),
    ("十一月のピアノの発表会", "発表会は十一月の最終日曜。", "2026-09-16T09:00:00", None),
    ("十月に記録した結婚式", "結婚式が十一月にある。", "2026-10-22T09:00:00", None),   # recorded-month mode ignores the text
    ("十月に記録した結婚式", "結婚式が十一月にある。", "2026-08-18T09:00:00", "date"),
    ("十二月の予約", "予約はいつでもできる。", "2026-09-16T09:00:00", None),            # memory has no month: nothing to compare
    ("娘の遠足の集合時間", "息子の遠足。朝八時に集合。", "2026-11-02T09:00:00", "person"),
    ("田中さんと決めたこと", "同僚の田中さんと相談した。", "2026-08-06T09:00:00", None),
    ("福岡への出張は何泊", "来週大阪に二泊で出張する。", "2026-11-04T09:00:00", "place"),
    ("車検の費用はいくら", "車検が来月。代車を頼む。", "2026-10-09T09:00:00", "attr"),
    ("車検はいつ", "車検が来月。代車を頼む。", "2026-10-09T09:00:00", None),
    ("買った炊飯器の保証期間", "新しいものを比べる。", "2026-08-30T09:00:00", "state"),
    ("運動会", "運動会がある。", "2026-09-11T09:00:00", None),                       # no condition in the query
])
def test_mismatch(query, text, recorded, expected):
    assert nm.mismatch(query, text, recorded) == expected


def test_months_and_kinship_extraction_do_not_overmatch():
    assert nm.months("十二月と一月と3月と十月") == {12, 1, 3, 10}
    assert nm.persons("叔父の法事") == {"叔父"}      # 叔父 must not also yield 父
    assert nm.persons("大丈夫") == set()             # 夫 is deliberately not a kinship word


def _info():
    return {"a": {"text": "十一月の発表会", "recorded_at": "2026-09-01T00:00:00"},
            "b": {"text": "十二月の発表会", "recorded_at": "2026-09-02T00:00:00"},
            "c": {"text": "雑談", "recorded_at": "2026-09-03T00:00:00"}}


def _ev(d, r3_fires=False):
    sims = [(k, 0.9 - i * 0.01) for i, k in enumerate("abc")]
    b2 = [] if r3_fires else ["a"]
    return {"d": d, "a_kw": d, "a_nat": d, "evidence": nm.er.Evidence(sims, [], b2, d, {})}


Q = {"query": "十二月の発表会", "relevant": []}


def test_gate_gives_notice_when_top1_fails_but_drop_only_answers_with_the_rest():
    ev = _ev(["a", "b", "c"])
    assert nm.run("D", Q, ev, _info())["output"] == "answer"
    assert nm.run("D+CC", Q, ev, _info())["output"] == "mismatch_notice"
    drop = nm.run("D+CC (drop only)", Q, ev, _info())
    assert drop["output"] == "answer" and drop["answer"] == ["b", "c"]
    assert nm.run("D+CC", Q, _ev(["b", "a"]), _info())["answer"] == ["b"]   # top1 matches -> answered without the failing result
    assert nm.run("D+CC (drop only)", Q, _ev(["a"]), _info())["output"] == "mismatch_notice"  # nothing left


def test_r3_reject_flag_and_empty_results():
    ev = _ev(["a", "b"], r3_fires=True)
    assert nm.run("D+R3", Q, ev, _info()) == {"output": "reject", "answer": [], "flags": {}}
    flagged = nm.run("D+R3(flag)", Q, ev, _info())
    assert flagged["output"] == "low_confidence" and flagged["answer"] == ["a", "b"]  # results are kept, only marked
    assert nm.run("D", Q, _ev([]), _info())["output"] == "reject"                      # no results at all counts as a rejection
    assert nm.run("D+R3(flag)+CC", Q, ev, _info())["output"] == "mismatch_notice"     # a failed condition outranks the flag
