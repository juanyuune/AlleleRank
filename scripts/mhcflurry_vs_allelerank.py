"""Weighted test metrics of MHCflurry next to AlleleRank (Table 3), with paired differences and a cluster bootstrap
over source proteins, on all test peptides.  CPU only, uses saved scores.

  python scripts/mhcflurry_vs_allelerank.py --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2

Reads results/final/testall_<tag>.npz (AlleleRank, keys mrr, hit1, hit5, hit10, peptides, alleles) and
results/final/testall_mhcflurry.npz (keys peptides, alleles, S = -presentation percentile). Ties between alleles are
broken by allele order (stable sort), as in the T-cell analysis. Ground truth, weights and clusters follow
rank_test_all.py: known alleles = positives in val + test, weights = true multi-allele share (rule i), clusters = source
proteins. Every value is a lower bound because a missing label is an untested allele.
"""
import argparse, os, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--mhc", default="results/final/testall_mhcflurry.npz")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()


def metrics(S, known):
    order = np.argsort(-S, axis=1, kind="stable")
    rank_of = np.empty_like(order)
    rows = np.arange(S.shape[0])[:, None]
    rank_of[rows, order] = np.arange(S.shape[1])[None, :]
    best = np.array([rank_of[i, k].min() for i, k in enumerate(known)])
    return {"mrr": 1.0 / (best + 1), "hit1": (best < 1).astype(float), "hit5": (best < 5).astype(float),
            "hit10": (best < 10).astype(float)}


z = np.load(a.mhc, allow_pickle=False)
peps = [str(x) for x in z["peptides"]]
alleles = [str(x) for x in z["alleles"]]
S_mhc = z["S"].astype(np.float64)
d = pd.read_csv(a.data, keep_default_na=False, na_values=[""])
d["is_hla"] = d.is_hla.astype(str).eq("True")
d = d[d.is_hla]
aidx = {x: i for i, x in enumerate(alleles)}
ks = d[(d.label == 1) & d.split.isin(["val", "test"])]
ka = ks.groupby("pep").mhc.apply(lambda s: sorted(set(aidx[x] for x in s if x in aidx)))
known = [ka[p] for p in peps]
multi = np.array([len(k) >= 2 for k in known])
w_true = float(multi.mean())
n = len(peps)

ours = []
for t in a.tags:
    zz = np.load(os.path.join(a.outdir, f"testall_{t}.npz"), allow_pickle=False)
    if [str(x) for x in zz["peptides"]] != peps or [str(x) for x in zz["alleles"]] != alleles:
        sys.exit(f"{t}: peptides or alleles differ from the MHCflurry file")
    ours.append({k: zz[k] for k in ["mrr", "hit1", "hit5", "hit10"]})
series = {"AlleleRank (mean of seeds)": {k: np.mean([o[k] for o in ours], axis=0) for k in ours[0]}}
prior = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(alleles).fillna(0).values
series["frequency prior"] = metrics(np.tile(np.log(prior + 1.0), (n, 1)), known)
series["MHCflurry 2.0"] = metrics(S_mhc, known)

wt = np.where(multi, w_true / max(multi.sum(), 1), (1 - w_true) / max((~multi).sum(), 1))
tp = d[(d.split == "test") & (d.label == 1)].groupby("pep").prot.agg(lambda s: s.value_counts().index[0])
cid = pd.factorize(pd.Series(peps).map(tp))[0]
if (cid < 0).any():
    sys.exit("some test peptides have no source protein")
G = int(cid.max()) + 1
CIDX = np.random.default_rng(a.seed).integers(0, G, size=(a.boot, G))


def ci(x):
    sv = np.bincount(cid, weights=wt * x, minlength=G)
    sw = np.bincount(cid, weights=wt, minlength=G)
    bs = sv[CIDX].sum(axis=1) / sw[CIDX].sum(axis=1)
    return float((wt * x).sum() / wt.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt(x, signed=False):
    m, lo, hi = ci(x)
    return f"{m:+.3f} ({lo:+.3f} to {hi:+.3f})" if signed else f"{m:.3f} ({lo:.3f}-{hi:.3f})"


print(f"{n} test peptides ({int(multi.sum())} with >= 2 known alleles; true share {w_true:.3f}); {G} source proteins; "
      f"intervals resample source proteins ({a.boot}) and exclude seed variance\n")
for m, name in [("mrr", "MRR"), ("hit1", "top-1"), ("hit5", "top-5"), ("hit10", "top-10")]:
    print(name + ", weighted")
    for s, v in series.items():
        print(f"   {s:28s} {fmt(v[m])}")
print("\nMRR by number of known alleles (point estimates)")
for s, v in series.items():
    print(f"   {s:28s} multi {v['mrr'][multi].mean():.3f}   single {v['mrr'][~multi].mean():.3f}")
print("\npaired differences in weighted MRR")
o, m_, p_ = (series["AlleleRank (mean of seeds)"]["mrr"], series["MHCflurry 2.0"]["mrr"], series["frequency prior"]["mrr"])
print("   AlleleRank - MHCflurry:      ", fmt(o - m_, True))
print("   MHCflurry - frequency prior: ", fmt(m_ - p_, True))
print("   AlleleRank - frequency prior:", fmt(o - p_, True))
print("\nMHCflurry's training data probably overlaps the MUNIS test peptides (UNVERIFIED), which favours MHCflurry here.")
print("Every value is a lower bound: an allele without a label is untested.")