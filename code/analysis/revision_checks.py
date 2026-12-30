"""Recompute three checks reported in the revised paper from the released per-question outputs.

Run from the repository root:  python code/analysis/revision_checks.py

1. Gain of two-hop retrieval over dense retrieval when titles are removed from both the dense input and the graph.
2. Gated all@5 with title bonus zero (graph unchanged) against titles also removed from the graph.
3. Supporting-passage counts on sample C, including gated TitleLink (dense ranking where the gate fires,
   TitleLink otherwise), on the 66,635- and 500,002-passage pools.
Intervals are paired percentile bootstrap, 10,000 resamples, seed 0; post hoc and unadjusted.
"""
import json

import numpy as np


def load(path):
    return {r["qid"]: r for r in map(json.loads, open(path))}


def diff_ci(d):
    rng = np.random.default_rng(0)
    means = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f"{100 * d.mean():+.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


used = set(load("results/eval_v2_seed0/dense.jsonl")) | set(load("results/eval_v2_seed1/dense.jsonl"))


def ids_for(name, recs):
    return [q for q in recs if name != "751" or q not in used]


def folder(name):
    return "hotpotC" if name == "751" else name


print("1. Titles removed from both inputs: two-hop minus dense (all@5, points)")
for name in ["hotpotA", "hotpotB", "hotpotC", "751", "2wiki", "musique"]:
    base = f"results_r1/blind_factorial/{folder(name)}/"
    dense = load(base + "blind_dense.jsonl")
    ids = ids_for(name, dense)
    for system in ["twohop", "twohop_gate"]:
        other = load(base + f"blind_linksoff_{system}.jsonl")
        d = np.array([other[q]["all_support"] - dense[q]["all_support"] for q in ids])
        print(f"   {name:8} {system:12} n={len(ids)}  {diff_ci(d)}")

print("2. Title bonus zero with graph unchanged, minus titles removed from the graph (gated all@5, points)")
for name, tb0 in [("751", "hotpotC"), ("2wiki", "2wiki"), ("musique", "musique")]:
    kept = load(f"results_r1/tb0/{tb0}/two_hop_tb0_gate.jsonl")
    removed = load(f"results_r1/blind_factorial/{folder(name)}/real_linksoff_twohop_gate.jsonl")
    ids = ids_for(name, removed)
    d = np.array([kept[q]["all_support"] - removed[q]["all_support"] for q in ids])
    print(f"   {name:8} n={len(ids)}  {diff_ci(d)}")

print("3. Supporting passages in the top five, sample C")
for pool in ["66k_std", "500k_std"]:
    base = f"results_h200/scale500k/{pool}/"
    dense, tl, two, gate = (load(base + n + ".jsonl") for n in ["dense", "titlelink", "two_hop", "two_hop_gate"])
    tl_gate = {q: dense[q] if gate[q]["gated"] else tl[q] for q in dense}
    for label, system in [("dense", dense), ("titlelink", tl), ("titlelink+gate", tl_gate), ("two-hop", two),
                          ("two-hop+gate", gate)]:
        recall = [system[q]["recall"] for q in dense]
        print(f"   {pool:9} {label:15} none={sum(r == 0 for r in recall)} "
              f"one={sum(system[q]['recall'] > 0 and not system[q]['all_support'] for q in dense)} "
              f"both={int(sum(system[q]['all_support'] for q in dense))} "
              f"gain={sum(system[q]['recall'] > dense[q]['recall'] for q in dense)} "
              f"loss={sum(system[q]['recall'] < dense[q]['recall'] for q in dense)}")
