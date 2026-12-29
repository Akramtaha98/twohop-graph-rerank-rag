"""Paired comparison of the gated two-hop method with the tuned baselines (All@5).

    python -m kgrag.r1_table7        (from code/)

Prints All@5 per system and, for ours minus each baseline, the difference, a paired bootstrap 95% CI (10,000 resamples)
and the exact two-sided McNemar p-value. "unseen751" = sample C questions that are in neither sample A nor sample B.
"""
import json
from math import comb
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2] / "results_r1"
SETS = ["hotpotA", "hotpotB", "hotpotC", "unseen751", "2wiki", "musique"]
FILES = {"dense": "tuned_baselines/{}/dense", "ours": "blind_factorial/{}/real_linkson_twohop_gate",
         "sprig": "tuned_sprig_wide/{}/sprig_tuned", "linear": "tuned_baselines/{}/linear_tuned"}


def read(system, s):
    path = R / (FILES[system].format(s) + ".jsonl")
    return {r["qid"]: int(r["all_support"]) for r in map(json.loads, path.read_text().splitlines())}


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def main():
    rng = np.random.default_rng(0)
    for s in SETS:
        src = "hotpotC" if s == "unseen751" else s
        runs = {k: read(k, src) for k in FILES}
        ids = sorted(runs["ours"])
        if s == "unseen751":
            seen = set(read("ours", "hotpotA")) | set(read("ours", "hotpotB"))
            ids = [q for q in ids if q not in seen]
        x = {k: np.array([v[q] for q in ids]) for k, v in runs.items()}
        print(f"{s} (n={len(ids)}): " + "  ".join(f"{k} {100 * v.mean():.1f}" for k, v in x.items()))
        for base in ("sprig", "linear"):
            d = x["ours"] - x[base]
            boot = 100 * d[rng.integers(0, len(d), (10000, len(d)))].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            p = mcnemar(int((d > 0).sum()), int((d < 0).sum()))
            print(f"    ours - {base}: {100 * d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]  p={p:.2g}")


if __name__ == "__main__":
    main()
