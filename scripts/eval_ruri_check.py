"""Week 3 Run A: do the ruri-v3-30m ONNX variants (fp32 vs int8, third-party conversion) agree? Usage: eval_ruri_check.py [--json OUT.json]

Embeds the synthetic fixture's documents (title + summary + transcript, prefix "検索文書: ") and queries (prefix
"検索クエリ: ") with model.onnx (fp32) and model_int8.onnx from $VOICE_MEMORY_EVAL_MODEL_DIR (default
/tmp/spike_models/ruri; both under onnx/). Reports (a) cosine similarity between the two variants' vectors for the
same text, (b) per-query Spearman rank correlation of the 120 similarities and top-10 overlap, (c) method C
Recall@5 / Recall@10 / MRR for each variant. It cannot compare against the original PyTorch model (torch is not installed).
Also reports batch-composition sensitivity (batch size 1 vs 16) for both variants as a noise floor for (a).
"""
import argparse, importlib.util, json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("VOICE_MEMORY_EVAL_MODEL_DIR", "/tmp/spike_models/ruri"))
QPREFIX, PPREFIX = "検索クエリ: ", "検索文書: "

_spec = importlib.util.spec_from_file_location("spike_embed", ROOT / "scripts" / "spike_embed.py")
spike = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(spike)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation (ranks by argsort; ties are negligible for float similarities)."""
    def ranks(x):
        r = np.empty(len(x)); r[np.argsort(x, kind="stable")] = np.arange(len(x)); return r
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def retrieval(sims: np.ndarray, keys: list[str], queries: list[dict]) -> dict:
    r5, r10, rr = [], [], []
    for i, q in enumerate(queries):
        if not q["relevant"]:
            continue
        order = [keys[j] for j in np.argsort(-sims[i], kind="stable")]
        rel = set(q["relevant"])
        r5.append(len(rel & set(order[:5])) / len(rel)); r10.append(len(rel & set(order[:10])) / len(rel))
        rr.append(next((1 / (p + 1) for p, k in enumerate(order) if k in rel), 0.0))
    return {"n": len(r5), "R@5": float(np.mean(r5)), "R@10": float(np.mean(r10)), "MRR": float(np.mean(rr))}


def summarize(x: np.ndarray) -> dict:
    return {"min": float(x.min()), "mean": float(x.mean()), "max": float(x.max())}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--json")
    a = ap.parse_args()
    fx = json.loads((ROOT / "tests" / "fixtures" / "search_eval.json").read_text(encoding="utf-8"))
    keys = [m["key"] for m in fx["memories"]]
    docs = [PPREFIX + f"{m['title']}\n{m['summary']}\n{m['transcript']}" for m in fx["memories"]]
    queries = [QPREFIX + q["query"] for q in fx["queries"]]
    tok = str(MODEL_DIR / "tokenizer.json")
    emb = {n: spike.Embedder(str(MODEL_DIR / "onnx" / f), tok) for n, f in (("fp32", "model.onnx"), ("int8", "model_int8.onnx"))}
    D = {n: e.encode(docs) for n, e in emb.items()}
    Q = {n: e.encode(queries) for n, e in emb.items()}
    D1, Q1 = emb["fp32"].encode(docs, bs=1), emb["fp32"].encode(queries, bs=1)
    D1i, Q1i = emb["int8"].encode(docs, bs=1), emb["int8"].encode(queries, bs=1)
    S = {n: Q[n] @ D[n].T for n in emb}
    S1, S1i = Q1 @ D1.T, Q1i @ D1i.T
    cos = lambda x, y: np.sum(x * y, axis=1)
    sp = np.array([spearman(S["fp32"][i], S["int8"][i]) for i in range(len(queries))])
    ov = np.array([len(set(np.argsort(-S["fp32"][i])[:10]) & set(np.argsort(-S["int8"][i])[:10])) / 10 for i in range(len(queries))])
    top1_same = float(np.mean([np.argmax(S["fp32"][i]) == np.argmax(S["int8"][i]) for i in range(len(queries))]))
    out = {
        "same_text_cosine_fp32_vs_int8": {"documents": summarize(cos(D["fp32"], D["int8"])), "queries": summarize(cos(Q["fp32"], Q["int8"]))},
        "same_text_cosine_fp32_bs16_vs_bs1": {"documents": summarize(cos(D["fp32"], D1)), "queries": summarize(cos(Q["fp32"], Q1))},
        "same_text_cosine_int8_bs16_vs_bs1": {"documents": summarize(cos(D["int8"], D1i)), "queries": summarize(cos(Q["int8"], Q1i))},
        "similarity_abs_diff_fp32_vs_int8": summarize(np.abs(S["fp32"] - S["int8"])),
        "per_query_spearman_fp32_vs_int8": summarize(sp),
        "per_query_top10_overlap_fp32_vs_int8": summarize(ov),
        "top1_identical_fraction": top1_same,
        "method_C_fp32": retrieval(S["fp32"], keys, fx["queries"]),
        "method_C_int8": retrieval(S["int8"], keys, fx["queries"]),
        "method_C_fp32_bs1": retrieval(S1, keys, fx["queries"]),
        "method_C_int8_bs1": retrieval(S1i, keys, fx["queries"]),
        "no_match_top1_sim": {n: summarize(np.array([S[n][i].max() for i, q in enumerate(fx["queries"]) if not q["relevant"]])) for n in emb},
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
