"""Week 3 Run A: rejection rules on top of method D (hybrid). Usage: eval_reject.py [--json OUT.json]

D ranks every memory, so a no_match query still gets results. A rule looks at the evidence for one query and
returns True to reject (return nothing). Each rule is scored on: no_match queries still answered (of 10), queries with
relevant memories wrongly rejected (of 54) and D's Recall@5 / Recall@10 / MRR after rejection (a rejected query scores 0).

Evidence per query (reusing scripts/eval_methods.py):
  sims   C cosine similarities of all memories, best first          words  B2 content words of the query
  b2     B2 result ids (OR search; whole candidate list)            d      D result ids (plain B + C, RRF)
  texts  title + summary + transcript + tags per memory

R1(t)  C top1 similarity < t                                         t in {0.80, 0.85}
R2(m)  C top1 - top2 similarity < m (no clear winner)                m swept, see PARAM_SWEEP
R3     B2 candidates and C top10 share no memory
R4(h)  no B2 content word occurs in D's top1 memory text AND that memory's C similarity < h
R5(t)  R3 or R1(t) (reject when either fires)
Parameters other than the two R1 values are swept on the same 64 queries they are scored on: treat any
"best" value as optimistic (see docs/eval/week3-reject-design.md).
"""
import argparse, importlib.util, json, sys, tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("eval_methods", ROOT / "scripts" / "eval_methods.py")
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)
es = em.es

TOP_N = 10          # C top-N used by R3
HIGH_SIM = 0.85     # "high level" for R4 (same high value as R1)
PARAM_SWEEP = {"R1": (0.80, 0.82, 0.84, 0.85), "R2": (0.005, 0.01, 0.02, 0.03), "R4": (0.82, 0.85, 0.88)}


@dataclass
class Evidence:
    sims: list[tuple[str, float]]
    words: list[str]
    b2: list[str]
    d: list[str]
    texts: dict[str, str]


Rule = Callable[[Evidence], bool]


def r1(t: float) -> Rule:
    return lambda ev: ev.sims[0][1] < t


def r2(m: float) -> Rule:
    return lambda ev: len(ev.sims) > 1 and ev.sims[0][1] - ev.sims[1][1] < m


def r3(top_n: int = TOP_N) -> Rule:
    return lambda ev: not (set(ev.b2) & {k for k, _ in ev.sims[:top_n]})


def r4(high: float = HIGH_SIM) -> Rule:
    def rule(ev: Evidence) -> bool:
        if not ev.d:
            return False
        top = ev.d[0]
        sim = dict(ev.sims)[top]
        return not any(w in ev.texts[top] for w in ev.words) and sim < high
    return rule


def r5(t: float = 0.80, top_n: int = TOP_N) -> Rule:
    a, b = r3(top_n), r1(t)
    return lambda ev: a(ev) or b(ev)


def gather(fixture: dict, work: Path) -> list[tuple[dict, Evidence]]:
    """Run C / B2 / B / D once per query on the fixture DB; keys are fixture keys, not DB ids."""
    ids = es.build_db(fixture, work / "reject.db")
    key_of = {v: k for k, v in ids.items()}
    texts = {m["key"]: "\n".join([m["title"], m["summary"], m["transcript"], *m["tags"]]) for m in fixture["memories"]}
    out = []
    for q in fixture["queries"]:
        p = work / "reject.db"
        sims = [(key_of[i], s) for i, s in em.vector_scores(q["query"], p)]
        b2 = [key_of[i] for i in em.search_b2(q["query"], p)]
        d = [key_of[i] for i in em.search_d(q["query"], p)]
        out.append((q, Evidence(sims, em.content_words(q["query"], em.CONTENT_POS_B2), b2, d, texts)))
    return out


def apply_rule(rule: Rule | None, data: list[tuple[dict, Evidence]]) -> dict:
    rows = []
    for q, ev in data:
        rejected = bool(rule and rule(ev))
        ranked = [] if rejected else ev.d
        rows.append({**q, "rejected": rejected, "returned": len(ranked), **es.score(ranked, set(q["relevant"]))})
    rel = [r for r in rows if not es.is_no_match(r)]
    nm = [r for r in rows if es.is_no_match(r)]
    m = es.mean(rel)
    return {"no_match_answered": sum(not r["rejected"] for r in nm), "no_match_n": len(nm),
            "relevant_rejected": sum(r["rejected"] for r in rel), "relevant_n": len(rel),
            "recall@5": m["recall@5"], "recall@10": m["recall@10"], "mrr": m["rr"],
            "recall@5_by_category": {c: es.mean([r for r in rel if r["category"] == c])["recall@5"]
                                     for c in sorted({r["category"] for r in rel})},
            "rejected_relevant_ids": [r["id"] for r in rel if r["rejected"]],
            "answered_no_match_ids": [r["id"] for r in nm if not r["rejected"]]}


def candidates() -> dict[str, Rule]:
    c: dict[str, Rule] = {f"R1({t:.2f})": r1(t) for t in PARAM_SWEEP["R1"]}
    c.update({f"R2({m:.3f})": r2(m) for m in PARAM_SWEEP["R2"]})
    c["R3"] = r3()
    c["R3(B2 top10)"] = r3_top10_b2()
    c.update({f"R4({h:.2f})": r4(h) for h in PARAM_SWEEP["R4"]})
    c["R5(R3+R1 0.80)"] = r5(0.80)
    return c


def r3_top10_b2() -> Rule:
    """Sensitivity variant of R3: only B2's first 10 results count as candidates."""
    return lambda ev: not ({*ev.b2[:TOP_N]} & {k for k, _ in ev.sims[:TOP_N]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        data = gather(es.load_fixture(), Path(d))
    results = {"D (no rejection)": apply_rule(None, data)}
    results.update({name: apply_rule(rule, data) for name, rule in candidates().items()})
    print(f"{'rule':<18}{'no_match answered':>18}{'relevant rejected':>19}{'R@5':>8}{'R@10':>8}{'MRR':>8}{'exact':>8}{'short':>8}")
    for name, r in results.items():
        print(f"{name:<18}{r['no_match_answered']:>14}/{r['no_match_n']}{r['relevant_rejected']:>15}/{r['relevant_n']}"
              f"{r['recall@5']:>8.3f}{r['recall@10']:>8.3f}{r['mrr']:>8.3f}"
              f"{r['recall@5_by_category']['exact']:>8.3f}{r['recall@5_by_category']['short']:>8.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
