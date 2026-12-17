"""Issue #16: near-miss no_match evaluation. Usage: eval_near_miss.py [--json OUT.json]

Adds tests/fixtures/near_miss_eval.json (1 memory + 10 near-miss queries + 10 positive controls, synthetic) to the base
fixture at eval time (the base file is untouched) and measures, per query set and never pooled:
  far  = the 10 existing no_match queries (topic absent)     near = 10 near misses (same event, one condition differs)
  pos  = 10 positive controls (condition matches)            base = the 54 existing queries with relevant memories
Output classes per query: reject | mismatch_notice | low_confidence | answer. False positive (far / near) = "answer":
a close memory returned as the answer with no mention of any difference. Positive controls score Recall@5 (a query
that is rejected or answered with a mismatch notice scores 0; a low-confidence answer keeps its results).

Pipelines (all evaluation-only; method D and the rules are NOT in production, src/ is untouched):
  A            production search_memories(order="bm25")            D            hybrid RRF of B and C (week 2)
  D+R3         reject when R3 fires (week 3)                        D+R3(flag)   R3 fires -> return results marked low_confidence
  +CC          condition check (below) on the top-5, after the rule
Condition check (CC), rule-based, no model: conditions are extracted from the query and compared with each result.
  date    absolute month in the query vs months in the memory text (or the recorded_at month when the query says
          記録/メモ/書いた); needs both sides to carry a month, otherwise nothing is claimed
  person  kinship words / 〜さん・先生・部長 in the query vs the same in the memory text; mismatch when disjoint
  place   gazetteer (PLACES) in the query vs the memory text, same rule
  attr    the noun before 「は＋いくら/いつ/何…」 must occur in the memory text
  state   a completed-state word in the query (買った…) against a memory that only has prospective words (探す…)
Gate: if the top-1 result fails a condition the output is mismatch_notice (it names that memory and the failed
condition); otherwise results that fail are dropped from the answer. "drop only" (sensitivity) never gives a notice
unless all top-5 results fail.
The checker was written by the same author as the 20 cases: its numbers are an upper bound for this kind of checker.
"""
import argparse, importlib.util, json, re, sys, tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("eval_reject", ROOT / "scripts" / "eval_reject.py")
er = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(er)
em, es = er.em, er.es

EXTRA = ROOT / "tests" / "fixtures" / "near_miss_eval.json"
OUTPUTS = ("reject", "mismatch_notice", "low_confidence", "answer")

# ---- condition check --------------------------------------------------------------------------

NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "十一": 11, "十二": 12}
MONTH_RE = re.compile(r"(十[一二]?|[一二三四五六七八九]|\d{1,2})月")
KIN_RE = re.compile(r"叔父|叔母|義母|義父|祖父|祖母|息子|母|父|娘|弟|妹|妻|兄|姉")
NAME_RE = re.compile(r"[一-龥]{1,3}(?:さん|先生|部長)")
PLACES = ("大阪", "京都", "札幌", "小樽", "北海道", "沖縄", "箱根", "熱海", "福岡", "東京", "名古屋", "横浜", "神戸", "ハワイ")
ATTR_RE = re.compile(r"(.+?)は(?:いくら|いつ|何|どれ|どの|どこ|誰)")
COMPLETED = ("買った", "購入後", "購入した", "設置した", "届いた")
PROSPECTIVE = ("探す", "比べる", "検討", "考えている", "買いたい", "選ぶ")


def months(text: str) -> set[int]:
    return {int(NUM.get(m, m)) for m in MONTH_RE.findall(text)}


def persons(text: str) -> set[str]:
    return set(KIN_RE.findall(text)) | set(NAME_RE.findall(text))


def places(text: str) -> set[str]:
    return {p for p in PLACES if p in text}


def mismatch(query: str, text: str, recorded_at: str) -> str | None:
    """Name of the first failed condition of this memory against the query, or None."""
    qm = months(query)
    if qm:
        mm = {int(recorded_at[5:7])} if re.search(r"記録|メモ|書いた", query) else months(text)
        if mm and not qm & mm:
            return "date"
    qp, mp = persons(query), persons(text)
    if qp and mp and not qp & mp:
        return "person"
    ql, ml = places(query), places(text)
    if ql and ml and not ql & ml:
        return "place"
    m = ATTR_RE.match(query)
    if m and m.group(1).split("の")[-1] not in text:
        return "attr"
    if any(w in query for w in COMPLETED) and any(w in text for w in PROSPECTIVE) and not any(w in text for w in COMPLETED):
        return "state"
    return None


# ---- pipelines --------------------------------------------------------------------------------

PIPELINES = {  # name -> (ranking source, R3 mode, condition check: None | "gate" | "drop")
    "A": ("A", None, None), "A+CC": ("A", None, "gate"),
    "D": ("D", None, None), "D+R3": ("D", "reject", None), "D+R3(flag)": ("D", "flag", None),
    "D+CC": ("D", None, "gate"), "D+CC (drop only)": ("D", None, "drop"),
    "D+R3+CC": ("D", "reject", "gate"), "D+R3(flag)+CC": ("D", "flag", "gate"),
}


def run(pipe: str, q: dict, ev: dict, info: dict) -> dict:
    """-> {"output": class, "answer": [keys that would be shown]} for one query."""
    src, r3mode, cc = PIPELINES[pipe]
    ranked = (ev["a_kw"] if pipe.startswith("A") else ev["d"])[:5]
    if not ranked:
        return {"output": "reject", "answer": [], "flags": {}}
    if r3mode and er.r3()(ev["evidence"]):
        if r3mode == "reject":
            return {"output": "reject", "answer": [], "flags": {}}
        low = True
    else:
        low = False
    flags = {}
    if cc:
        for k in ranked:
            f = mismatch(q["query"], info[k]["text"], info[k]["recorded_at"])
            if f:
                flags[k] = f
    answer = [k for k in ranked if k not in flags]
    if cc and (not answer or (cc == "gate" and ranked[0] in flags)):
        return {"output": "mismatch_notice", "answer": [], "flags": flags}
    return {"output": "low_confidence" if low else "answer", "answer": answer, "flags": flags}


# ---- evidence + scoring -----------------------------------------------------------------------

def merged_fixture(with_extra: bool = True) -> dict:
    base = es.load_fixture()
    if not with_extra:
        return base
    extra = json.loads(EXTRA.read_text(encoding="utf-8"))
    keys = {m["key"] for m in base["memories"]}
    assert not keys & {m["key"] for m in extra["memories"]}, "extra memory key collides with the base fixture"
    return {**base, "memories": base["memories"] + extra["memories"], "queries": base["queries"] + extra["queries"]}


def gather(fixture: dict, work: Path) -> list[tuple[dict, dict]]:
    ids = es.build_db(fixture, work / "nm.db")
    key_of = {v: k for k, v in ids.items()}
    p = work / "nm.db"
    texts = {m["key"]: "\n".join([m["title"], m["summary"], m["transcript"], *m["tags"]]) for m in fixture["memories"]}
    out = []
    for q in fixture["queries"]:
        sims = [(key_of[i], s) for i, s in em.vector_scores(q["query"], p)]
        b2 = [key_of[i] for i in em.search_b2(q["query"], p)]
        d = [key_of[i] for i in em.search_d(q["query"], p)]
        ev = er.Evidence(sims, em.content_words(q["query"], em.CONTENT_POS_B2), b2, d, texts)
        out.append((q, {"evidence": ev, "d": d,
                        "a_nat": [key_of[i] for i in em.search_a(q["query"], p)],
                        "a_kw": [key_of[i] for i in em.search_a(q.get("query_kw", q["query"]), p)]}))
    return out


def group_of(q: dict, far_ids: set[str]) -> str:
    return {"near_miss": "near", "positive_control": "pos"}.get(q["category"]) or ("far" if q["id"] in far_ids else "base")


def evaluate(pipe: str, data, info, far_ids: set[str]) -> dict:
    rows = []
    for q, ev in data:
        r = run(pipe, q, ev, info)
        rows.append({"id": q["id"], "group": group_of(q, far_ids), "shift": q.get("shift"), "output": r["output"],
                     "flags": r["flags"], "answer": r["answer"], "top5": ev["a_kw" if pipe.startswith("A") else "d"][:5],
                     **es.score(r["answer"], set(q["relevant"]))})
    res = {}
    for g in ("far", "near", "pos", "base"):
        rs = [r for r in rows if r["group"] == g]
        res[g] = {"n": len(rs), "outputs": {o: sum(r["output"] == o for r in rs) for o in OUTPUTS}}
        if g in ("far", "near"):
            fp = [r["id"] for r in rs if r["output"] == "answer"]
            res[g].update(false_positives=len(fp), false_positive_ids=fp)
        else:
            res[g].update(recall_at_5=es.mean(rs)["recall@5"], lost_ids=[r["id"] for r in rs if r["recall@5"] == 0],
                          blocked_ids=[r["id"] for r in rs if r["output"] in ("reject", "mismatch_notice")])
    res["near_by_shift"] = {s: sum(r["output"] == "answer" for r in rows if r["group"] == "near" and r["shift"] == s)
                            for s in ("date", "person", "attribute", "state", "place")}
    res["rows"] = rows
    return res


def measure(work: Path, with_extra: bool = True) -> dict:
    fx = merged_fixture(with_extra)
    base_ids = {q["id"] for q in es.load_fixture()["queries"]}
    far_ids = {q["id"] for q in es.load_fixture()["queries"] if es.is_no_match(q)}
    data = gather(fx, work)
    info = {m["key"]: {"text": "\n".join([m["title"], m["summary"], m["transcript"], *m["tags"]]), "recorded_at": m["recorded_at"]}
            for m in fx["memories"]}
    out = {name: evaluate(name, data, info, far_ids) for name in PIPELINES}
    # A with the natural-language (unspaced) query: AND over whitespace terms means the whole phrase is one term
    nat = [(q, {**ev, "a_kw": ev["a_nat"]}) for q, ev in data]
    out["A (natural-language query)"] = evaluate("A", nat, info, far_ids)
    return out


def regression(work: Path) -> dict:
    """Base-fixture queries with and without the extra memory. Adding a memory shifts every dense rank below it by one,
    so exact top-10 order may move; what must not move is each query's Recall@5/@10 and MRR. Also lists the base
    queries whose top 5 / top 10 now contain the added memory or whose top-5 set changed."""
    base_q = {q["id"] for q in es.load_fixture()["queries"]}
    new_keys = {m["key"] for m in json.loads(EXTRA.read_text(encoding="utf-8"))["memories"]}
    ranks = {}
    for label, extra in (("without", False), ("with", True)):
        fx = merged_fixture(extra)
        fx = {**fx, "queries": [q for q in fx["queries"] if q["id"] in base_q]}
        w = work / label
        w.mkdir()
        ranks[label] = gather(fx, w)
    out = {}
    for m, field in (("A", "a_nat"), ("D", "d")):
        changed, top5_set, intr5, intr10 = [], [], [], []
        for (q, e0), (_, e1) in zip(ranks["without"], ranks["with"]):
            rel = set(q["relevant"])
            if es.score(e0[field], rel) != es.score(e1[field], rel):
                changed.append(q["id"])
            if set(e0[field][:5]) != set(e1[field][:5]):
                top5_set.append(q["id"])
            if new_keys & set(e1[field][:5]):
                intr5.append(q["id"])
            if new_keys & set(e1[field][:10]):
                intr10.append(q["id"])
        out[m] = {"queries": len(ranks["with"]), "score_changed": changed, "top5_set_changed": top5_set,
                  "added_memory_in_top5": intr5, "added_memory_in_top10": intr10}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        results = measure(Path(d))
        reg_dir = Path(d) / "reg"
        reg_dir.mkdir()
        reg = regression(reg_dir)
    print(f"{'pipeline':<28}{'far FP':>8}{'near FP':>9}{'pos R@5':>9}{'pos blocked':>13}{'base R@5':>10}  near outputs (reject/notice/lowconf/answer)")
    for name, r in results.items():
        o = r["near"]["outputs"]
        print(f"{name:<28}{r['far']['false_positives']:>6}/10{r['near']['false_positives']:>7}/10{r['pos']['recall_at_5']:>9.2f}"
              f"{len(r['pos']['blocked_ids']):>11}/10{r['base']['recall_at_5']:>10.3f}  "
              f"{o['reject']}/{o['mismatch_notice']}/{o['low_confidence']}/{o['answer']}")
    print("regression (base 64 queries, with vs without the added memory):", json.dumps(reg, ensure_ascii=False))
    if args.json:
        meta = {"measured_on": "2026-12-17", "fixture": "tests/fixtures/search_eval.json + tests/fixtures/near_miss_eval.json",
                "model": "sirasagi62/ruri-v3-30m-ONNX revision cdf9391f1ff2198daa8f63f7ccf97d7b3e7415a0, onnx/model_int8.onnx",
                "groups": {"far": "10 existing no_match (q55-q64)", "near": "10 near misses n01-n10",
                           "pos": "10 positive controls p01-p10", "base": "54 existing queries with relevant memories"},
                "note": "method D, R3 and the condition check are evaluation-only; not in production"}
        Path(args.json).write_text(json.dumps({"meta": meta, "pipelines": results, "regression": reg}, ensure_ascii=False, indent=2),
                                   encoding="utf-8")


if __name__ == "__main__":
    main()
