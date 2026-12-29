"""Second set of revision runs.

  sprigwide : SPRIG-style baseline on a wider grid (several values selected by r1_controls.tune sat on the lower edge).
              Selection on the same 500 HotpotQA train questions; the selected setting is then run once on every evaluation set.
  breakdown : per-component latency of the two-hop and TitleLink paths, one question at a time (no batching).

    python -m kgrag.r1_more sprigwide --out ../results_r1/tuned_sprig_wide
    python -m kgrag.r1_more breakdown --pool_size 500000 --cache ../cache --out ../results_r1/latency_breakdown
"""
import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import data as D
from .controls import cached_dense
from .r1_controls import NER, SETS, grid, load, record, save, sprig_run
from .retrievers import Dense, Hybrid2, SprigLike
from .scale500k import build_pool, prewarm_spacy
from .timing import sync

WIDE = grid(alpha=[0.05, 0.15, 0.3, 0.5, 0.85], seeds_k=[1, 2, 3, 5, 10], rrf=[1, 5, 10, 60],
            w=[0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8, 0.9, 0.95])


def sprigwide(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exs, passages = D.load_hotpot(None, a.n_train, 0, split="train")
    dense = Dense(a.dense, cache=True).fit(passages)
    rows = []
    for c, ranked in sprig_run(SprigLike(dense, ner=NER).fit(passages), exs, WIDE):
        recs = [record(e, p) for e, p in zip(exs, ranked)]
        rows.append({**c, "all_support": float(np.mean([r["all_support"] for r in recs])),
                     "recall": float(np.mean([r["recall"] for r in recs]))})
    best = max(rows, key=lambda r: (r["all_support"], r["recall"]))
    cfg = {k: best[k] for k in ("alpha", "seeds_k", "rrf", "w")}
    (out / "train_grid_sprig_wide.json").write_text(json.dumps({"n_train": len(exs), "best": best, "grid": rows}, indent=1))
    print("BEST", best, flush=True)
    for sname in a.sets:
        exs, passages = load(sname, a.n)
        dense = Dense(a.dense, cache=True).fit(passages)
        _, ranked = next(sprig_run(SprigLike(dense, ner=NER).fit(passages), exs, [cfg]))
        summary = {"n_passages": len(passages), "chosen": cfg}
        save(out / sname, "sprig_tuned", [record(e, p) for e, p in zip(exs, ranked)], summary)
        (out / sname / "summary.json").write_text(json.dumps(summary, indent=1))
    print("SPRIGWIDE_DONE", flush=True)


class Clock:
    def __init__(self):
        self.ms = defaultdict(float)
        self.t = 0.0

    def start(self):
        self.t = time.perf_counter()

    def lap(self, name):
        now = time.perf_counter()
        self.ms[name] += 1000 * (now - self.t)
        self.t = now


def _minmax(x):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def staged(h, q, k, c):
    """Same computation as Hybrid2.search, with a timer between stages. Returns (ranking, gated)."""
    g, dense = h.g, h.dense

    def dense_scores(text):
        qe = dense.st.encode(["Represent this sentence for searching relevant passages: " + text], normalize_embeddings=True)
        sync()
        c.lap("encode")
        s = (dense.E @ qe[0]).ravel()
        c.lap("dense_scoring")
        return s

    c.start()
    d = dense_scores(q)
    dn = _minmax(d)
    c.lap("normalisation")
    qset = set(g.query_entities(q))
    c.lap("entity_lookup")
    if h.gate != "none":
        skip = h._skip(q, d, k, None, qset)
        c.lap("gate_check")
        if skip:
            sel = list(np.argsort(-d)[:k])
            c.lap("final_ranking")
            return sel, True
    first = np.argsort(-d)[: h.m]
    w = np.exp((dn[first] - dn[first].max()) / h.tau)
    w = w / w.max()
    boost = np.zeros(g.n)
    c.lap("first_hop_selection")
    for p, wp in zip(first, w):
        cols = g.A.indices[g.A.indptr[p] : g.A.indptr[p + 1]]
        bridge = [j for j in cols if j not in qset]
        if not bridge:
            c.lap("candidate_construction")
            continue
        cand = np.unique(np.concatenate([g.Ac.indices[g.Ac.indptr[j] : g.Ac.indptr[j + 1]] for j in bridge]))
        cand = cand[cand != p]
        if len(cand) == 0:
            c.lap("candidate_construction")
            continue
        tl = np.isin(h.title_col[cand], bridge).astype(float)
        c.lap("candidate_construction")
        if h.mode == "title_only":
            boost[cand] = np.maximum(boost[cand], wp * h.tb * tl)
            c.lap("boost_update")
            continue
        sc = dense_scores(h._expand(q, p))
        s2n = _minmax(sc)
        c.lap("normalisation")
        boost[cand] = np.maximum(boost[cand], wp * (s2n[cand] + h.tb * tl))
        c.lap("boost_update")
    sel = list(np.argsort(-(dn + h.gamma * boost))[:k])
    c.lap("final_ranking")
    return sel, False


def breakdown(a):
    exs, passages, n_dev = build_pool(a.pool_size, 2, 1000)
    prewarm_spacy(passages, a.spacy_procs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    qs = [e["question"] for e in exs][: a.lat_n + a.lat_warmup]
    for pas in (passages, passages[:n_dev]):
        dense = cached_dense(pas, a.cache)
        h = Hybrid2(dense, m=3, gamma=0.3, tb=0.5, ner="both", gate="none").fit(pas)
        res = {"n_passages": len(pas), "n_timed_questions": len(qs) - a.lat_warmup, "repeats": a.lat_repeats,
               "batch_size": 1, "note": "encoder on GPU (synchronised after each encode); scoring and graph steps in NumPy on CPU",
               "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}
        for name, mode, gate, gamma in (("two_hop", "two_hop", "none", 0.3), ("two_hop_gate", "two_hop", "titles", 0.3),
                                        ("titlelink", "title_only", "none", 1.0), ("titlelink_gate", "title_only", "titles", 1.0)):
            h.mode, h.gate, h.gamma = mode, gate, gamma
            mismatch = sum(staged(h, q, 5, Clock())[0] != h.search(q, 5)[0] for q in qs)
            for q in qs[: a.lat_warmup]:
                staged(h, q, 5, Clock())
            clock, gated, n = Clock(), 0, 0
            for _ in range(a.lat_repeats):
                for q in qs[a.lat_warmup :]:
                    gated += staged(h, q, 5, clock)[1]
                    n += 1
            comp = {k: round(v / n, 3) for k, v in clock.ms.items()}
            res[name] = {"components_ms": comp, "total_ms": round(sum(comp.values()), 2), "gate_share": round(gated / n, 4),
                         "ranking_mismatches_vs_search": int(mismatch)}
            print(len(pas), name, res[name], flush=True)
        (out / f"breakdown_{len(pas)}.json").write_text(json.dumps(res, indent=1))
    print("BREAKDOWN_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["sprigwide", "breakdown"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n_train", type=int, default=500)
    ap.add_argument("--dense", default="bge")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--pool_size", type=int, default=500000)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--lat_n", type=int, default=100)
    ap.add_argument("--lat_warmup", type=int, default=10)
    ap.add_argument("--lat_repeats", type=int, default=3)
    ap.add_argument("--spacy_procs", type=int, default=8)
    a = ap.parse_args()
    {"sprigwide": sprigwide, "breakdown": breakdown}[a.task](a)


if __name__ == "__main__":
    main()
