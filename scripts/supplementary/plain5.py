"""Plain head vs MCNN head, ranking loss, all folds, from the saved per-peptide files.
Weighted MRR = (1-W) * mean MRR of single-label peptides + W * mean MRR of multi-label peptides, W = 0.172.
Paired peptide bootstrap within each fold, folds averaged (intervals omit training-run variation: one seed).
Usage: python scripts/supplementary/plain5.py [--folds 0 1 2 3 4]"""
import argparse, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--W", type=float, default=0.172)
ap.add_argument("--nboot", type=int, default=2000)
ap.add_argument("--A", default="results/loss/rescore_pp_whole/l_rank_f{f}_n2000.npz")
ap.add_argument("--B", default="results/plm/rescore_pp_whole/nomcnn_rank_f{f}_n2000.npz")
a = ap.parse_args()
W = a.W
def wm(mrr, multi):
    return (1 - W) * mrr[~multi].mean() + W * mrr[multi].mean()
data = []
for f in a.folds:
    A = np.load(a.A.format(f=f)); B = np.load(a.B.format(f=f))
    assert (A["pep"] == B["pep"]).all(), f"fold {f}: the two runs scored different peptides"
    multi = A["n_known"] > 1
    assert (multi == (B["n_known"] > 1)).all()
    data.append((A["mrr"], B["mrr"], multi))
    print(f"fold {f}: MCNN {wm(A['mrr'], multi):.4f}  plain {wm(B['mrr'], multi):.4f}  diff {wm(B['mrr'], multi) - wm(A['mrr'], multi):+.4f}  (n={len(multi)}, multi={multi.sum()})")
point = np.mean([wm(b, m) - wm(x, m) for x, b, m in data])
print(f"mean MCNN {np.mean([wm(x, m) for x, b, m in data]):.4f}  mean plain {np.mean([wm(b, m) for x, b, m in data]):.4f}")
rng = np.random.default_rng(0); boots = []
for _ in range(a.nboot):
    ds = []
    for x, b, m in data:
        i1 = rng.choice(np.where(~m)[0], (~m).sum()); i2 = rng.choice(np.where(m)[0], m.sum())
        idx = np.concatenate([i1, i2]); mm = np.concatenate([np.zeros(len(i1), bool), np.ones(len(i2), bool)])
        ds.append(wm(b[idx], mm) - wm(x[idx], mm))
    boots.append(np.mean(ds))
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"plain minus MCNN, mean over {len(data)} folds: {point:+.3f} ({lo:+.3f} to {hi:+.3f}); folds with a lower plain head: {sum(wm(b,m)<wm(x,m) for x,b,m in data)} of {len(data)}")