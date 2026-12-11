#!/usr/bin/env python3
"""Paired comparison of two sets of seeds on the T-cell table (read-only, CPU only).

Per peptide, takes the mean over seeds of a metric for set A and for set B (same peptides, same
order, checked), and reports A - B with a 95% peptide-bootstrap interval, for 'all' and 'strict'.
Method rows compared: A 'model' vs B 'model' and A 'model' vs B 'model+prior'.

Usage:
  python3.11 scripts/compare_tcell.py \
     --a full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 \
     --b full_rank_s0 full_rank_s1 full_rank_s2 --dir results/tcell --boot 2000 \
     | tee results/tcell/compare_noflank_vs_flank.txt
Intervals resample peptides only; they do not include variation between seeds.
"""
import argparse
import numpy as np

METRICS = ["mrr", "top1", "top5", "top10", "recall5"]


def load(tags, d, subset, method, metric):
    return np.stack([np.load(f"{d}/tcell_{t}_pp.npz", allow_pickle=True)[f"{subset}/{method}/{metric}"]
                     for t in tags]).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--dir", default="results/tcell")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    print(f"A = {a.a}\nB = {a.b}")
    for subset in ["all", "strict"]:
        pa = np.load(f"{a.dir}/tcell_{a.a[0]}_pp.npz", allow_pickle=True)[f"{subset}/pep"]
        for t in a.a[1:] + a.b:
            pt = np.load(f"{a.dir}/tcell_{t}_pp.npz", allow_pickle=True)[f"{subset}/pep"]
            assert len(pt) == len(pa) and (pt == pa).all(), f"peptide order differs for {t}"
        n = len(pa)
        idx = rng.integers(0, n, size=(a.boot, n))
        print(f"\n=== subset: {subset} (n = {n}) ===")
        for mb in ["model", "model+prior"]:
            print(f"  A model - B {mb}, mean of seeds [95% CI]")
            for k in METRICS:
                d = load(a.a, a.dir, subset, "model", k) - load(a.b, a.dir, subset, mb, k)
                bs = d[idx].mean(1)
                print(f"    {k:<8} {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f},{np.percentile(bs, 97.5):+.4f}]")


if __name__ == "__main__":
    main()