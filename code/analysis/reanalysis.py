"""Re-analyses from saved per-question files (no model is re-run).
usage: python reanalysis.py <repo_dir> <hotpot_dev.parquet>"""
import json, sys, math, collections
from pathlib import Path
import numpy as np, pyarrow.parquet as pq

repo, parquet = Path(sys.argv[1]), sys.argv[2]
R = repo / "results"
load = lambda p: {r["qid"]: r for r in map(json.loads, open(p))}
sf = {r["id"]: set(r["supporting_facts"]["title"]) for r in pq.read_table(parquet, columns=["id", "supporting_facts"]).to_pylist()}
rng = np.random.default_rng(0)

def boot(d, groups=None, B=10000):
    if groups is None:
        groups = list(range(len(d)))
    _, g = np.unique(groups, return_inverse=True)
    s, n = np.bincount(g, weights=d), np.bincount(g)
    idx = rng.integers(0, len(n), (B, len(n)))
    m = s[idx].sum(1) / n[idx].sum(1)
    return 100 * d.mean(), 100 * np.percentile(m, 2.5), 100 * np.percentile(m, 97.5)

def mcnemar(a, b):
    x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)

def components(ids):
    parent = {q: q for q in ids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    seen = {}
    for q in ids:
        for t in sf[q]:
            if t in seen: parent[find(q)] = find(seen[t])
            else: seen[t] = q
    return [find(q) for q in ids]

C = {s: load(R / f"eval_v2_seed2/{s}.jsonl") for s in ["dense", "titlelink", "hybrid2", "hybrid2_gate", "ce_dense"]}
used = set(load(R / "eval_v2_seed0/dense.jsonl")) | set(load(R / "eval_v2_seed1/dense.jsonl"))
ids = [q for q in C["dense"] if q not in used]
grp = components(ids)
print(f"## 1. Sample C disjoint: n={len(ids)}, evidence-sharing clusters={len(set(grp))}, largest={max(collections.Counter(grp).values())}")
v = {s: np.array([C[s][q]["all_support"] for q in ids]) for s in C}
pairs = [("hybrid2_gate", "dense"), ("titlelink", "dense"), ("hybrid2", "dense"), ("ce_dense", "dense"), ("titlelink", "hybrid2_gate"), ("hybrid2_gate", "hybrid2"), ("hybrid2_gate", "ce_dense")]
ps = [mcnemar(v[a], v[b]) for a, b in pairs]
holm, run = [0] * len(ps), 0
for rank, i in enumerate(np.argsort(ps)):
    run = max(run, min(1, ps[i] * (len(ps) - rank))); holm[i] = run
for (a, b), p, h in zip(pairs, ps, holm):
    d = v[a] - v[b]
    m, lo, hi = boot(d); _, glo, ghi = boot(d, grp)
    print(f"{a:13s} vs {b:13s} {m:+5.1f} question CI [{lo:+.1f},{hi:+.1f}]  cluster CI [{glo:+.1f},{ghi:+.1f}]  McNemar p={p:.2g} Holm p={h:.2g}")
for s in C: print(f"   All@5 {s}: {100*v[s].mean():.1f}")

print("\n## 2. Supporting passages in top-5: dense -> method (counts of questions)")
def trans(name, d, m):
    q = list(d)
    a = np.array([round(d[i]["recall"] * 2) for i in q]); b = np.array([round(m[i]["recall"] * 2) for i in q])
    t = collections.Counter(zip(a, b))
    print(f"{name}: none {(a==0).sum()}->{(b==0).sum()}, one {(a==1).sum()}->{(b==1).sum()}, both {(a==2).sum()}->{(b==2).sum()} | gained>=1 passage {(b>a).sum()}, lost>=1 {(b<a).sum()}, any->none {((a>0)&(b==0)).sum()}, none->any {((a==0)&(b>0)).sum()}, both->not both {((a==2)&(b<2)).sum()}")
    print("   matrix", {f"{int(x)}->{int(y)}": c for (x, y), c in sorted(t.items())})
for pool in ["66k_std", "500k_std"]:
    base = repo / "results_h200/scale500k" / pool
    d = load(base / "dense.jsonl")
    for s in ["titlelink", "two_hop", "two_hop_gate"]:
        trans(f"{pool} {s}", d, load(base / f"{s}.jsonl"))

print("\n## 3. Gate behaviour by question type (All@5)")
for tag, folder in [("HotpotQA-A", "eval_v2_seed0"), ("HotpotQA-B", "eval_v2_seed1"), ("HotpotQA-C", "eval_v2_seed2"), ("2Wiki", "eval_2wiki"), ("MuSiQue", "eval_musique")]:
    g, u = load(R / folder / "hybrid2_gate.jsonl"), load(R / folder / "hybrid2.jsonl")
    by = collections.defaultdict(list)
    for q in g: by[g[q]["qtype"] if tag != "MuSiQue" else g[q]["qtype"][:4]].append(q)
    for t, qs in sorted(by.items()):
        fired = [q for q in qs if g[q]["gated"]]
        harm = sum(g[q]["all_support"] < u[q]["all_support"] for q in fired)
        good = sum(g[q]["all_support"] > u[q]["all_support"] for q in fired)
        print(f"{tag:11s} {t:18s} n={len(qs):4d} fired={len(fired):4d} ({100*len(fired)/len(qs):5.1f}%)  false bypass={harm:3d}  helpful bypass={good:3d}")

print("\n## 4. Answers where BOTH gated two-hop and TitleLink retrieve all supporting passages")
for tag, folder in [("A", "eval_v2_seed0"), ("B", "eval_v2_seed1")]:
    g, t = load(R / folder / "hybrid2_gate.jsonl"), load(R / folder / "titlelink.jsonl")
    if "em" not in next(iter(g.values())) or "em" not in next(iter(t.values())):
        print(f"{tag}: per-question EM/F1 not saved for both systems"); continue
    cats = {"both complete": lambda x, y: x and y, "only two-hop complete": lambda x, y: x and not y, "only TitleLink complete": lambda x, y: y and not x, "neither": lambda x, y: not x and not y}
    for c, f in cats.items():
        qs = [q for q in g if f(g[q]["all_support"] == 1, t[q]["all_support"] == 1)]
        out = f"{tag} {c:24s} n={len(qs):4d}"
        for k in ["em", "f1"]:
            d = np.array([g[q][k] - t[q][k] for q in qs])
            m, lo, hi = boot(d)
            out += f" | {k.upper()} two-hop {100*np.mean([g[q][k] for q in qs]):.1f} TL {100*np.mean([t[q][k] for q in qs]):.1f} diff {m:+.1f} [{lo:+.1f},{hi:+.1f}]"
        print(out)
