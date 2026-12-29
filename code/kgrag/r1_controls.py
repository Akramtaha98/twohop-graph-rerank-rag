"""Revision controls (retrieval only, All@5 / R@5).

  blind : dense input (real titles vs doc_i) x graph title links (on vs off). Gate decisions are those of the full
          system (real titles, links on) and are held fixed in all four cells. "Links off" = the graph is built without
          title entities and without the title bonus; a title written inside passage text can still be extracted.
  tune  : SPRIG-style and LinearRAG-style baselines tuned on HotpotQA TRAIN questions (seed 0, n=500, as for the
          proposed method), then evaluated once with default and tuned settings on every evaluation set.

    python -m kgrag.r1_controls blind --out ../results_r1/blind_factorial
    python -m kgrag.r1_controls tune  --out ../results_r1/tuned_baselines
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from . import data as D
from . import metrics as M
from .retrievers import Dense, Hybrid2, LinearLike, SprigLike, _minmax

SETS = {"hotpotA": ("hotpot", 0), "hotpotB": ("hotpot", 1), "hotpotC": ("hotpot", 2), "2wiki": ("2wiki", 0), "musique": ("musique", 0)}
NER, K = "both", 5


def top(s):
    return [int(x) for x in np.argsort(-s)[:K]]


def record(e, pids, gated=False):
    return {"qid": e["qid"], "qtype": e.get("qtype", ""), "gated": bool(gated), "ranked": pids,
            "all_support": M.all_support_at_k(pids, e["sup_pids"]), "recall": M.recall_at_k(pids, e["sup_pids"])}


def save(out, name, recs, summary):
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    summary[name] = {k: round(100 * float(np.mean([r[k] for r in recs])), 2) for k in ("all_support", "recall")}
    print(out.name, name, summary[name], flush=True)


def load(name, n):
    ds, seed = SETS[name]
    return D.load(ds, None, n, seed)


def blind(a):
    for name in a.sets:
        exs, real = load(name, a.n)
        anon = [dict(p, title=f"doc_{i}") for i, p in enumerate(real)]
        nolink = [dict(p, title="") for p in real]  # graph input only: no title entity, no title bonus
        dense = {"real": Dense(a.dense, cache=True).fit(real), "blind": Dense(a.dense, cache=True).fit(anon)}
        texts = {"real": real, "blind": anon}
        ref = Hybrid2(dense["real"], m=3, gamma=0.3, tb=0.5, ner=NER, gate="titles").fit(real)
        gate = [ref._skip(e["question"], dense["real"].scores(e["question"]), K, e.get("qtype"),
                          set(ref.g.query_entities(e["question"]))) for e in exs]
        # the graph depends only on the passages given to it, so build the two graphs once and reuse them
        graphs = {"linkson": ref, "linksoff": Hybrid2(dense["real"], ner=NER).fit(nolink)}
        out, summary = Path(a.out) / name, {"n_passages": len(real), "gate_share": float(np.mean(gate))}
        for enc in ("real", "blind"):
            base = [top(dense[enc].scores(e["question"])) for e in exs]
            save(out, f"{enc}_dense", [record(e, p) for e, p in zip(exs, base)], summary)
            for links, built in graphs.items():
                systems = {"twohop": dict(gamma=0.3, mode="two_hop")}
                if links == "linkson":
                    systems["titlelink"] = dict(gamma=1.0, mode="title_only")
                for sname, kw in systems.items():
                    h = Hybrid2(dense[enc], m=3, tb=0.5, ner=NER, gate="none", **kw)
                    h.g, h.title_col = built.g, built.title_col
                    h.passages = texts[enc]  # the expanded query must use the same text as the dense input
                    ranked = [[int(x) for x in h.search(e["question"], K)[0]] for e in exs]
                    save(out, f"{enc}_{links}_{sname}", [record(e, p) for e, p in zip(exs, ranked)], summary)
                    save(out, f"{enc}_{links}_{sname}_gate",
                         [record(e, b if g else p, g) for e, p, b, g in zip(exs, ranked, base, gate)], summary)
        (out / "summary.json").write_text(json.dumps(summary, indent=1))


def ranks(s):
    r = np.empty(len(s))
    r[np.argsort(-s)] = np.arange(len(s))
    return r


def sprig_run(b, exs, configs):
    """Yield (config, rankings). PageRank is computed once per (alpha, seeds_k) and shared by the fusion settings."""
    for (alpha, seeds_k), group in itertools.groupby(sorted(configs, key=lambda c: (c["alpha"], c["seeds_k"])),
                                                     key=lambda c: (c["alpha"], c["seeds_k"])):
        cache = []
        for e in exs:
            d = b.dense.scores(e["question"])
            seed = np.zeros(b.g.n + b.g.m)
            best = np.argsort(-d)[:seeds_k]
            w = np.exp((d[best] - d[best].max()) / b.temp)
            seed[best] = w / w.sum()
            cache.append((ranks(d), ranks(b.g.ppr(seed, alpha)[: b.g.n])))
        for c in group:
            yield c, [top(c["w"] / (c["rrf"] + rd + 1) + (1 - c["w"]) / (c["rrf"] + rp + 1)) for rd, rp in cache]


def linear_run(b, exs, configs):
    """Same idea: with beta=0 LinearLike returns the PageRank order; here PageRank is recomputed once and fused per beta."""
    key = lambda c: (c["alpha"], c["hops"], c["bridge_k"])
    for (alpha, hops, bridge_k), group in itertools.groupby(sorted(configs, key=key), key=key):
        b.alpha, b.hops, b.bridge_k = alpha, hops, bridge_k
        captured, orig = [], b.g.ppr

        def spy(seed, al):
            pi = orig(seed, al)
            captured.append(pi[: b.g.n])
            return pi

        b.g.ppr = spy
        cache = []
        for e in exs:
            captured.clear()
            b.search(e["question"], K)
            d = b.dense.scores(e["question"])
            cache.append((d, _minmax(captured[0]) if captured else None))
        b.g.ppr = orig
        for c in group:
            yield c, [top(d) if p is None else top(c["beta"] * _minmax(d) + (1 - c["beta"]) * p) for d, p in cache]


def grid(**space):
    return [dict(zip(space, v)) for v in itertools.product(*space.values())]


BASELINES = {
    "sprig": (SprigLike, sprig_run, dict(alpha=0.15, seeds_k=5, rrf=60, w=0.5),
              grid(alpha=[0.15, 0.3, 0.5, 0.85], seeds_k=[3, 5, 10], rrf=[10, 60], w=[0.5, 0.7, 0.8, 0.9, 0.95])),
    "linear": (LinearLike, linear_run, dict(alpha=0.15, hops=2, bridge_k=10, beta=0.5),
               grid(alpha=[0.15, 0.3, 0.5, 0.85], hops=[1, 2], bridge_k=[5, 10], beta=[0.5, 0.7, 0.8, 0.9, 0.95])),
}


def tune(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    exs, passages = D.load_hotpot(None, a.n_train, 0, split="train")
    dense = Dense(a.dense, cache=True).fit(passages)
    chosen = {}
    for name, (cls, run, default, configs) in BASELINES.items():
        rows = []
        for c, ranked in run(cls(dense, ner=NER).fit(passages), exs, configs):
            recs = [record(e, p) for e, p in zip(exs, ranked)]
            rows.append({**c, "all_support": float(np.mean([r["all_support"] for r in recs])),
                         "recall": float(np.mean([r["recall"] for r in recs]))})
        best = max(rows, key=lambda r: (r["all_support"], r["recall"], all(r[k] == v for k, v in default.items())))
        chosen[name] = {k: best[k] for k in default}
        (out / f"train_grid_{name}.json").write_text(json.dumps({"n_train": len(exs), "best": best, "grid": rows}, indent=1))
        print("BEST", name, best, flush=True)
    for sname in a.sets:
        exs, passages = load(sname, a.n)
        dense = Dense(a.dense, cache=True).fit(passages)
        d_out, summary = out / sname, {"n_passages": len(passages), "chosen": chosen}
        save(d_out, "dense", [record(e, top(dense.scores(e["question"]))) for e in exs], summary)
        for name, (cls, run, default, _) in BASELINES.items():
            b = cls(dense, ner=NER).fit(passages)
            for tag, cfg in (("default", default), ("tuned", chosen[name])):
                _, ranked = next(run(b, exs, [cfg]))
                save(d_out, f"{name}_{tag}", [record(e, p) for e, p in zip(exs, ranked)], summary)
        (d_out / "summary.json").write_text(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["blind", "tune"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n_train", type=int, default=500)
    ap.add_argument("--dense", default="bge")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    a = ap.parse_args()
    {"blind": blind, "tune": tune}[a.task](a)


if __name__ == "__main__":
    main()
