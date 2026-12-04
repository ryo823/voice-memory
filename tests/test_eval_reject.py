"""Guards for scripts/eval_reject.py (rejection rules R1-R5 on synthetic evidence; no model needed) and eval_ruri_check helpers."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pytest.importorskip("janome")  # eval_methods imports fine without it, but the harness is eval-only
er = _load("eval_reject")
Evidence = er.Evidence


def ev(sims, words=(), b2=(), d=None, texts=None):
    sims = list(sims)
    keys = [k for k, _ in sims]
    return Evidence(sims, list(words), list(b2), keys if d is None else list(d), texts or {k: "" for k in keys})


def test_r1_rejects_below_threshold_only():
    e = ev([("a", 0.82), ("b", 0.70)])
    assert er.r1(0.85)(e) and not er.r1(0.80)(e)
    assert not er.r1(0.82)(e)  # threshold is inclusive of the boundary value


def test_r2_rejects_small_margin_and_keeps_clear_winner():
    assert er.r2(0.02)(ev([("a", 0.85), ("b", 0.84)]))
    assert not er.r2(0.02)(ev([("a", 0.90), ("b", 0.84)]))
    assert not er.r2(0.02)(ev([("a", 0.90)]))  # a single candidate has no runner-up to compare with


def test_r3_requires_b2_and_c_top10_to_overlap():
    sims = [(f"m{i}", 0.9 - i * 0.01) for i in range(12)]
    assert er.r3()(ev(sims, b2=[]))                       # B2 found nothing
    assert er.r3()(ev(sims, b2=["m10", "m11"]))           # B2 hits are outside C's top10
    assert not er.r3()(ev(sims, b2=["x", "m9"]))          # m9 is rank 10 in C
    assert er.r3_top10_b2()(ev(sims, b2=[f"x{i}" for i in range(10)] + ["m0"]))  # B2 rank 11 is ignored by the variant


def test_r4_needs_no_lexical_evidence_and_low_similarity():
    texts = {"a": "食洗機を設置した", "b": "晴れだった"}
    sims = [("a", 0.83), ("b", 0.70)]
    assert er.r4(0.85)(ev(sims, words=["食器", "洗う"], texts=texts))          # no word in top1 text, sim below high
    assert not er.r4(0.85)(ev(sims, words=["食洗機"], texts=texts))            # lexical evidence present
    assert not er.r4(0.80)(ev(sims, words=["食器"], texts=texts))              # similarity at/above the high level
    assert not er.r4(0.85)(ev([("a", 0.83)], words=["食器"], d=[], texts=texts))  # nothing returned, nothing to reject


def test_r4_uses_d_top1_not_c_top1():
    texts = {"a": "alpha", "b": "beta"}
    e = ev([("a", 0.84), ("b", 0.83)], words=["beta"], d=["b", "a"], texts=texts)
    assert not er.r4(0.85)(e)


def test_r5_is_union_of_r3_and_r1():
    sims = [("a", 0.90), ("b", 0.85)]
    assert er.r5(0.80)(ev(sims, b2=[]))                                   # R3 only
    assert er.r5(0.95)(ev(sims, b2=["a"]))                                # R1 only
    assert not er.r5(0.80)(ev(sims, b2=["a"]))


def test_apply_rule_scores_rejected_queries_as_zero_and_counts_no_match():
    rel = {"id": "q1", "category": "exact", "query": "x", "relevant": ["a"]}
    nm = {"id": "q2", "category": "no_match", "query": "y", "relevant": []}
    data = [(rel, ev([("a", 0.9), ("b", 0.8)])), (nm, ev([("b", 0.9), ("a", 0.8)]))]
    base = er.apply_rule(None, data)
    assert (base["no_match_answered"], base["relevant_rejected"], base["recall@5"]) == (1, 0, 1.0)
    cut = er.apply_rule(lambda e: e.sims[0][0] == "a", data)
    assert (cut["no_match_answered"], cut["relevant_rejected"], cut["recall@5"]) == (1, 1, 0.0)
    assert cut["rejected_relevant_ids"] == ["q1"] and cut["answered_no_match_ids"] == ["q2"]


def test_spearman_and_retrieval_helpers():
    rc = _load("eval_ruri_check")
    a = np.array([0.1, 0.5, 0.3, 0.9])
    assert rc.spearman(a, a) == pytest.approx(1.0)
    assert rc.spearman(a, -a) == pytest.approx(-1.0)
    sims = np.array([[0.9, 0.1, 0.2], [0.1, 0.2, 0.9]])
    qs = [{"relevant": ["k0"]}, {"relevant": []}]  # the no_match query is skipped
    r = rc.retrieval(sims, ["k0", "k1", "k2"], qs)
    assert r == {"n": 1, "R@5": 1.0, "R@10": 1.0, "MRR": 1.0}
