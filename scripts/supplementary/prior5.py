"""Per-fold weighted MRR and the prior effect (model + prior minus model), pair-wise and ranking loss, five folds.
Uses the per-peptide files saved by rank_eval_whole.py (keys mrr, mrr_prior, n_known). W = 0.172.
Paired peptide bootstrap within each fold, folds averaged (omits training-run variation).
Usage: python scripts/supplementary/prior5.py [--P pattern] [--R pattern]"""
import argparse, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--W", type=float, default=0.172)
ap.add_argument("--nboot", type=int, default=2000)
ap.add_argument("--P", default="results/cmp/rescore_pp_whole/s4_h500_f{f}_n2000.npz")
ap.add_argument("--R", default="results/loss/rescore_pp_whole/l_rank_f{f}_n2000.npz")
a = ap.parse_args(); W = a.W
def wm(x, m): return (1 - W) * x[~m].mean() + W * x[m].mean()
def load(p):
    d = {}
    for f in a.folds:
        z = np.load(p.format(f=f)); d[f] = z
    return d
P, R = load(a.P), load(a.R)
print("keys:", sorted(P[a.folds[0]].files))
def report(name, A, base, plus):
    diffs = []; data = []
    for f in a.folds:
        m = A[f]["n_known"] > 1; x, y = A[f][base], A[f][plus]
        data.append((x, y, m)); diffs.append(wm(y, m) - wm(x, m))
    print(f"{name}: per-fold base " + " ".join(f"{wm(x,m):.4f}" for x, y, m in data))
    print(f"{name}: per-fold plus-prior minus base " + " ".join(f"{d:+.3f}" for d in diffs) + f"   mean {np.mean(diffs):+.3f}")
    rng = np.random.default_rng(0); b = []
    for _ in range(a.nboot):
        ds = []
        for x, y, m in data:
            i1 = rng.choice(np.where(~m)[0], (~m).sum()); i2 = rng.choice(np.where(m)[0], m.sum())
            ix = np.concatenate([i1, i2]); mm = np.concatenate([np.zeros(len(i1), bool), np.ones(len(i2), bool)])
            ds.append(wm(y[ix], mm) - wm(x[ix], mm))
        b.append(np.mean(ds))
    lo, hi = np.percentile(b, [2.5, 97.5])
    print(f"{name}: prior effect {np.mean(diffs):+.3f} ({lo:+.3f} to {hi:+.3f}); folds with a drop: {sum(d<0 for d in diffs)} of {len(diffs)}; largest drop {min(diffs):+.3f}")
report("pair-wise", P, "mrr", "mrr_prior")
report("ranking  ", R, "mrr", "mrr_prior")
for f in a.folds:
    mP = P[f]["n_known"] > 1
    print(f"fold {f}: ranking-loss weighted MRR {wm(R[f]['mrr'], mP):.4f}")