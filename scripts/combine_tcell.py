#!/usr/bin/env python3
"""Combine the per-seed T-cell scoring files (read-only; no GPU, no model).

Reads results/tcell/tcell_<tag>_pp.npz for each tag, checks that all seeds scored
the same peptides in the same order, then reports, for the subsets 'all' and 'strict':
  * the mean over seeds of each per-peptide metric (primary report: 'model, mean of seeds'),
  * every seed on its own,
  * peptide-bootstrap 95% intervals (percentile; the same resampled peptides are used for
    every method, so differences are paired),
  * paired differences: model - prior, model+prior - prior, model - model+prior, model - random.

Notes
  * The intervals resample peptides, not source proteins (the IEDB export has no accession),
    so peptides from one antigen are treated as independent and the intervals are probably
    too narrow.
  * 'prior' and 'random' do not depend on the seed; they are averaged anyway (identical
    values if the random generator is seeded the same way). The script prints whether the
    three seeds agree for them.
  * The prior weight alpha of 'model+prior' was tuned separately for each seed on MUNIS
    validation peptides, so its seed-mean mixes three alphas.

Usage:
  python3.11 scripts/combine_tcell.py --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 \
      --dir results/tcell --boot 2000 | tee results/tcell/combined_noflank.txt
"""
import argparse
import numpy as np

METRICS = ["mrr", "top1", "top5", "top10", "recall5"]
METHODS = ["model", "model+prior", "prior", "random"]
DIFFS = [("model", "prior"), ("model+prior", "prior"),
         ("model", "model+prior"), ("model", "random")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--dir", default="results/tcell")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    zs = [np.load(f"{a.dir}/tcell_{t}_pp.npz", allow_pickle=True) for t in a.tags]
    print(f"seeds/tags: {a.tags}")
    rng = np.random.default_rng(a.seed)

    for subset in ["all", "strict"]:
        peps = [z[f"{subset}/pep"] for z in zs]
        for p in peps[1:]:
            assert len(p) == len(peps[0]) and (p == peps[0]).all(), "peptide order differs between seeds"
        n = len(peps[0])
        print(f"\n=== subset: {subset}  (n = {n} peptides) ===")

        # data[method][metric] -> (n_seeds, n)
        data = {m: {k: np.stack([z[f"{subset}/{m}/{k}"] for z in zs]) for k in METRICS} for m in METHODS}
        for m in ["prior", "random"]:
            same = np.allclose(data[m]["mrr"], data[m]["mrr"][0], atol=1e-12)
            print(f"  {m}: identical across seeds = {same}")
        mean = {m: {k: data[m][k].mean(0) for k in METRICS} for m in METHODS}

        idx = rng.integers(0, n, size=(a.boot, n))

        def ci(v):
            bs = v[idx].mean(1)
            return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

        print("\n  mean of seeds [95% CI, peptide bootstrap]")
        print(f"  {'method':<12}" + "".join(f"{k:>26}" for k in METRICS))
        for m in METHODS:
            row = ""
            for k in METRICS:
                mu, lo, hi = ci(mean[m][k])
                row += f"{mu:>9.4f} [{lo:.4f},{hi:.4f}]".rjust(26)
            print(f"  {m:<12}{row}")

        print("\n  each seed on its own (point estimates)")
        for m in ["model", "model+prior"]:
            for s, t in enumerate(a.tags):
                print(f"  {m:<12} {t:<24}" + "".join(f"{data[m][k][s].mean():>9.4f}" for k in METRICS))
            print(f"  {m:<12} {'range across seeds':<24}" +
                  "".join(f"{data[m][k].mean(1).max() - data[m][k].mean(1).min():>9.4f}" for k in METRICS))

        print("\n  paired differences, mean of seeds [95% CI]")
        for x, y in DIFFS:
            row = ""
            for k in METRICS:
                mu, lo, hi = ci(mean[x][k] - mean[y][k])
                row += f"{mu:>+9.4f} [{lo:+.4f},{hi:+.4f}]".rjust(28)
            print(f"  {x} - {y}")
            print("    " + "".join(f"{k:>28}" for k in METRICS))
            print("    " + row)

        print("\n  paired difference model - prior, per seed (MRR)")
        for s, t in enumerate(a.tags):
            mu, lo, hi = ci(data["model"]["mrr"][s] - data["prior"]["mrr"][s])
            print(f"    {t:<24} {mu:+.4f} [{lo:+.4f},{hi:+.4f}]")


if __name__ == "__main__":
    main()