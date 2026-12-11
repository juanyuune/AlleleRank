"""Effect of adding the allele prior (weight 0.5, untuned) to each model: weighted paired differences with bootstrap.
Reads results/*/rescore_pp_whole/*_n2000.npz. Changes no input file. Usage: python -I scripts/cv_prior_effect.py results"""
import glob, os, re, sys
import numpy as np, pandas as pd

W, NBOOT, SEED = 0.172, 5000, 1
root = sys.argv[1] if len(sys.argv) > 1 else "results"
CFG = {"pair-wise loss (s4_h500)": "s4_h500", "ranking loss (l_rank)": "l_rank"}
rng = np.random.default_rng(SEED)
pp = {}
for p in sorted(glob.glob(os.path.join(root, "*", "rescore_pp_whole", "*_n2000.npz"))):
    tag = os.path.basename(p)[:-len("_n2000.npz")]
    m = re.match(r"(.+)_f(\d+)$", tag)
    if m and m.group(1) in CFG.values():
        d = np.load(p, allow_pickle=False)
        pp[(m.group(1), int(m.group(2)))] = pd.DataFrame({"multi": np.asarray(d["n_known"]) > 1,
                                                           "mrr": d["mrr"].astype(float), "mrr_prior": d["mrr_prior"].astype(float),
                                                           "top1": d["top1"].astype(float), "top1_prior": d["top1_prior"].astype(float)})
def wf(df, col, i=None):
    s, m = df.loc[~df.multi, col].values, df.loc[df.multi, col].values
    if i is not None:
        s, m = s[i[0]], m[i[1]]
    return (1 - W) * s.mean() + W * m.mean()
rows = []
for name, c in CFG.items():
    folds = sorted(f for cc, f in pp if cc == c)
    frs = [pp[(c, f)] for f in folds]
    for met in ("mrr", "top1"):
        def eff(boot=None):
            return np.mean([wf(fr, met + "_prior", None if boot is None else boot[k]) - wf(fr, met, None if boot is None else boot[k]) for k, fr in enumerate(frs)])
        obs = eff()
        per = [round(float(wf(fr, met + "_prior") - wf(fr, met)), 3) for fr in frs]
        bs = []
        for _ in range(NBOOT):
            boot = [(rng.integers(0, int((~fr.multi).sum()), int((~fr.multi).sum())), rng.integers(0, int(fr.multi.sum()), int(fr.multi.sum()))) for fr in frs]
            bs.append(eff(boot))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"model": name, "metric": met, "folds": ",".join(map(str, folds)), "without_prior": round(float(np.mean([wf(fr, met) for fr in frs])), 3),
                     "with_prior_w0.5": round(float(np.mean([wf(fr, met + "_prior") for fr in frs])), 3),
                     "effect_of_prior": f"{obs:+.3f} ({lo:+.3f} to {hi:+.3f})", "per_fold": per})
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(os.path.join(root, "cv_prior_effect.csv"), index=False)