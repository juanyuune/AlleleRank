"""Shared 8-mer split of the test result: share of test peptides that share an 8-mer with a training positive peptide,
and the weighted MRR of AlleleRank (mean of seeds) for peptides without / with a shared 8-mer.
Weighted MRR = (1-W)*mean(single-allele) + W*mean(multi-allele), W = 0.172, known alleles = HLA positives in val + test.
Peptide bootstrap within each stratum (omits seed and protein variation). CPU only, reads saved files.
Usage: python scripts/kmer8.py [--tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2]"""
import argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", default=["full_noflank_rank_s0", "full_noflank_rank_s1", "full_noflank_rank_s2"])
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--dir", default="results/final")
ap.add_argument("--W", type=float, default=0.172)
ap.add_argument("--nboot", type=int, default=2000)
a = ap.parse_args(); W = a.W
d = pd.read_csv(a.data, keep_default_na=False, na_values=[""], usecols=["pep", "mhc", "label", "is_hla", "split"])
d = d[d.is_hla.astype(str).str.lower().isin(["true", "1"]) & (d.label == 1)]
tr = set(d.loc[d.split == "train", "pep"])
print("training positive HLA peptides:", len(tr), "(similarity audit reports 286961)")
K = set()
for p in tr:
    for i in range(len(p) - 7): K.add(p[i:i + 8])
vt = d[d.split.isin(["val", "test"])]
nk = vt.groupby("pep").mhc.nunique()
z = [np.load(f"{a.dir}/testall_{t}.npz", allow_pickle=True) for t in a.tags]
pep = [str(x) for x in z[0]["peptides"]]
for q in z[1:]: assert [str(x) for x in q["peptides"]] == pep, "peptide order differs"
mrr = np.mean([q["mrr"] for q in z], axis=0)
multi = np.array([nk.get(p, 1) > 1 for p in pep])
share = np.array([any(p[i:i + 8] in K for i in range(len(p) - 7)) for p in pep])
print(f"test peptides {len(pep)}, multi-allele {multi.sum()} ({multi.mean():.3f}); sharing an 8-mer with a training positive: {share.sum()} ({100*share.mean():.1f}%)")
def wm(x, m): return (1 - W) * x[~m].mean() + W * x[m].mean()
rng = np.random.default_rng(0)
for name, sel in [("no shared 8-mer", ~share), ("shared 8-mer", share), ("all", np.ones(len(pep), bool))]:
    x, m = mrr[sel], multi[sel]
    b = []
    for _ in range(a.nboot):
        i1 = rng.choice(np.where(~m)[0], (~m).sum()); i2 = rng.choice(np.where(m)[0], m.sum())
        b.append((1 - W) * x[i1].mean() + W * x[i2].mean())
    lo, hi = np.percentile(b, [2.5, 97.5])
    print(f"{name:16s} n={sel.sum():6d}  weighted MRR {wm(x, m):.4f} ({lo:.4f}-{hi:.4f})")