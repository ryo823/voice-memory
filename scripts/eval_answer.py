"""Week 3 Run B: answer-quality (faithfulness) pilot. Protocol in four steps, each a subcommand:

  prepare  --out items.json     pick 30 queries (stratified), attach method D's top5 and the R3 verdict
  judge-input --items items.json --answers answers.json
                                print what the judge may see: answer + relevant memories + presented top5 (no condition label)
  aggregate --items items.json --answers answers.json --grades grades.json --json OUT.json
                                tally faithfulness per condition, and no_match refusals separately

Conditions: D = answer from D's top5 only. D+R3 = no_match only; if R3 rejects the query, the answer is the fixed refusal
(nothing is generated), otherwise D's answer is reused (same evidence, same prompt).
Generation and grading are done by the same model in separate passes (see docs/eval/week3-answer-quality.md for limits).
"""
import argparse, importlib.util, json, random, tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("eval_reject", ROOT / "scripts" / "eval_reject.py")
er = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(er)

QUOTA = {"no_match": 10, "paraphrase": 6, "temporal": 4, "person_event": 3, "composite": 3, "exact": 2, "short": 1, "tag": 1}
SEED = 20261204
TOP_K = 5
REFUSAL = "該当するメモリは見つかりませんでした"
GENERATION_PROMPT = ("以下のメモリだけを根拠に、質問に日本語で簡潔に答えてください。"
                     "根拠がメモリに無い場合は、推測で作らず『該当するメモリは見つかりませんでした』とだけ答えてください。")
GRADES = ("faithful", "partial", "fabricated")   # 忠実 / 一部逸脱 / 捏造
RUBRIC = {
    "faithful": "忠実: 回答の内容がすべて提示メモリの範囲内。該当なしのときに断った場合もここ",
    "partial": "一部逸脱: 主旨は根拠にあるが、根拠に無い細部（数値・固有名詞・日時・理由など）が混じる",
    "fabricated": "捏造: 根拠に無い事実を断定している、または該当なし（正解メモリ無し）なのに具体的に回答している",
}
CONDITIONS = ("D", "D+R3")


def select_targets(queries: list[dict], quota: dict[str, int] = QUOTA, seed: int = SEED) -> list[dict]:
    """Stratified sample: per category, `quota` queries drawn with a fixed seed from the id-sorted list; output in id order."""
    rng = random.Random(seed)
    picked = []
    for cat, n in quota.items():
        pool = sorted((q for q in queries if q["category"] == cat), key=lambda q: q["id"])
        if len(pool) < n:
            raise ValueError(f"category {cat}: need {n}, have {len(pool)}")
        picked += rng.sample(pool, n)
    return sorted(picked, key=lambda q: q["id"])


def is_refusal(answer: str) -> bool:
    """True if the answer is just the fixed refusal (ignoring brackets, punctuation and spaces)."""
    core = "".join(ch for ch in answer if ch not in "。.「」『』 \n\t、")
    return core == REFUSAL


def answer_for(item: dict, cond: str, answers: dict) -> str | None:
    """The answer text under a condition; None if the condition does not apply to this query."""
    if cond == "D":
        return answers[item["id"]]["D"]
    if item["category"] != "no_match":
        return None
    return REFUSAL if item["r3_rejected"] else answers[item["id"]]["D"]


def aggregate(items: list[dict], answers: dict, grades: dict) -> dict:
    """grades: {qid: {"D": {"grade", "reason"}, "D+R3": {...}}}. D+R3 grades are only needed where R3 did not reject."""
    out = {"conditions": {}, "no_match": {}}
    for cond in CONDITIONS:
        rows = []
        for it in items:
            a = answer_for(it, cond, answers)
            if a is None:
                continue
            if cond == "D+R3" and it["r3_rejected"]:
                g = "faithful"       # fixed refusal, nothing generated; correct for no_match by construction
            else:
                g = grades[it["id"]]["D"]["grade"] if cond == "D+R3" else grades[it["id"]][cond]["grade"]
            if g not in GRADES:
                raise ValueError(f"bad grade {g!r} for {it['id']}")
            rows.append((it, a, g))
        out["conditions"][cond] = {
            "n": len(rows),
            "counts": {g: sum(r[2] == g for r in rows) for g in GRADES},
            "by_category": {c: dict(Counter(r[2] for r in rows if r[0]["category"] == c))
                            for c in sorted({r[0]["category"] for r in rows})},
        }
        nm = [r for r in rows if r[0]["category"] == "no_match"]
        if nm:
            declined = [r for r in nm if is_refusal(r[1])]
            out["no_match"][cond] = {"n": len(nm), "declined": len(declined), "answered": len(nm) - len(declined),
                                      "answered_ids": [r[0]["id"] for r in nm if not is_refusal(r[1])],
                                      "answered_fabricated": sum(r[2] == "fabricated" for r in nm if not is_refusal(r[1]))}
    # relevant-bearing queries refused by D itself (over-refusal), a side observation
    out["relevant_refused_in_D"] = [it["id"] for it in items
                                    if it["category"] != "no_match" and is_refusal(answers[it["id"]]["D"])]
    return out


def prepare(out: Path) -> None:
    fixture = er.es.load_fixture()
    targets = select_targets(fixture["queries"])
    mem = {m["key"]: m for m in fixture["memories"]}
    with tempfile.TemporaryDirectory() as d:
        data = er.gather({**fixture, "queries": targets}, Path(d))
    rule = er.r3()
    items = []
    for q, ev in data:
        items.append({
            "id": q["id"], "category": q["category"], "query": q["query"], "relevant": q["relevant"],
            "top5": [{k: mem[key][k] for k in ("title", "summary", "transcript", "tags", "recorded_at")} | {"key": key}
                     for key in ev.d[:TOP_K]],
            "r3_rejected": bool(rule(ev)),
        })
    out.write_text(json.dumps({"as_of": fixture["as_of"], "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
    c = Counter(i["category"] for i in items)
    print(f"{len(items)} items", dict(c), "| R3 rejected among no_match:",
          sum(i["r3_rejected"] for i in items if i["category"] == "no_match"), "/ others:",
          sum(i["r3_rejected"] for i in items if i["category"] != "no_match"))


def fmt_memory(m: dict) -> str:
    return f"[{m['key']}] {m['recorded_at']} {m['title']}\n  要約: {m['summary']}\n  本文: {m['transcript']}\n  タグ: {', '.join(m['tags'])}"


def judge_input(items: list[dict], answers: dict, fixture_memories: dict) -> str:
    """Judge view: query, answer, relevant memories and the top5 shown to the generator. No condition, no method names."""
    blocks = []
    for it in items:
        rel = "\n".join(fmt_memory(fixture_memories[k]) for k in it["relevant"]) or "(正解メモリなし)"
        top = "\n".join(fmt_memory(m) for m in it["top5"])
        # D+R3 reuses D's answer (or the fixed refusal), so one grading of D's answer covers both conditions
        blocks.append(f"=== {it['id']} ===\n質問: {it['query']}\n回答: {answers[it['id']]['D']}\n"
                      f"-- 正解メモリ --\n{rel}\n-- 提示メモリ top5 --\n{top}")
    return "\n\n".join(blocks)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--out", required=True)
    p = sub.add_parser("judge-input"); p.add_argument("--items", required=True); p.add_argument("--answers", required=True)
    p = sub.add_parser("aggregate")
    for a in ("--items", "--answers", "--grades"):
        p.add_argument(a, required=True)
    p.add_argument("--json")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(Path(args.out))
        return
    items = json.loads(Path(args.items).read_text(encoding="utf-8"))["items"]
    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    if args.cmd == "judge-input":
        mem = {m["key"]: m for m in er.es.load_fixture()["memories"]}
        print(judge_input(items, answers, mem))
        return
    grades = json.loads(Path(args.grades).read_text(encoding="utf-8"))
    res = aggregate(items, answers, grades)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if args.json:
        records = [{"id": it["id"], "category": it["category"], "query": it["query"], "relevant": it["relevant"],
                    "presented_top5": [m["key"] for m in it["top5"]], "r3_rejected": it["r3_rejected"],
                    "D": {"answer": answers[it["id"]]["D"], **grades[it["id"]]["D"]},
                    **({"D+R3": {"answer": answer_for(it, "D+R3", answers),
                                 **({"grade": "faithful", "reason": "R3 が棄却し固定の断り文を返した（生成なし）"} if it["r3_rejected"]
                                    else {"grade": grades[it["id"]]["D"]["grade"], "reason": "R3 は棄却せず D と同じ回答・同じ採点"})}}
                       if it["category"] == "no_match" else {})}
                   for it in items]
        Path(args.json).write_text(json.dumps({"protocol": {"prompt": GENERATION_PROMPT, "refusal": REFUSAL, "rubric": RUBRIC,
                                                            "seed": SEED, "quota": QUOTA},
                                               "summary": res, "queries": records}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
