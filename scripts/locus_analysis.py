#!/usr/bin/env python3
"""Per-locus (HLA-A / -B / -C ...) results for the MUNIS test set and the IEDB T-cell table (CPU only; no model).

Locus of a peptide = the gene letter of its KNOWN alleles (HLA-A..., HLA-B..., HLA-C...).  A peptide whose known
alleles come from more than one gene is put in group 'multi-locus'.  Nothing is re-scored: per-peptide reciprocal ranks
come from the saved files.

MUNIS test set (31,959 peptides):  results/final/testall_<tag>.npz  (arrays: peptides, alleles, n_known, mrr, ...).
   Known alleles = alleles of the positive rows of the val and test splits of derived/el_train_dedup_split.csv
   (same definition as the ranking benchmark; n_known is checked against the saved n_known).
   Model = mean over the given seeds of the per-peptide MRR.  Prior = alleles ranked by number of training positives
   (ties by allele order); the overall prior MRR is printed so that it can be compared with the value in Table 13.
   Intervals: 95% bootstrap over SOURCE PROTEINS (clusters), as in the main benchmark.
IEDB T-cell table:  results/tcell/tcell_<tag>_pp.npz (keys '<subset>/pep', '<subset>/model/mrr', '<subset>/prior/mrr')
   and derived/tcell_test_pairs.csv for the known alleles.  Intervals resample peptides (no accession).
Usage:
  python3.11 scripts/locus_analysis.py --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 \
      | tee results/final/locus_analysis.txt
"""
import argparse, re
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--dir", default="results/final")
ap.add_argument("--tcell_dir", default="results/tcell")
ap.add_argument("--pairs", default="derived/tcell_test_pairs.csv")
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)


def locus_of(alleles):
    L = {re.match(r"HLA-([A-Z])", x).group(1) for x in alleles}
    return next(iter(L)) if len(L) == 1 else "multi-locus"


def ci_mean(v, cl=None):
    """mean and 95% interval; cl = cluster ids (resample clusters) or None (resample items)."""
    v = np.asarray(v, float)
    if cl is None:
        idx = rng.integers(0, len(v), size=(a.boot, len(v)))
        bs = v[idx].mean(1)
    else:
        u, inv = np.unique(cl, return_inverse=True)
        S = np.bincount(inv, weights=v, minlength=len(u))
        C = np.bincount(inv, minlength=len(u)).astype(float)
        idx = rng.integers(0, len(u), size=(a.boot, len(u)))
        bs = S[idx].sum(1) / C[idx].sum(1)
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def table(title, groups, model, prior, cl, extra=None):
    print(f"\n{title}")
    print(f"  {'group':<12}{'n':>7}   {'MRR model [95% CI]':<26}{'MRR prior':>10}   {'model - prior [95% CI]':<28}{extra[0] if extra else ''}")
    for g in sorted(set(groups), key=lambda x: (x == "multi-locus", x)):
        m = groups == g
        n = int(m.sum())
        mu, lo, hi = ci_mean(model[m], None if cl is None else cl[m])
        d, dlo, dhi = ci_mean((model - prior)[m], None if cl is None else cl[m])
        ex = extra[1](g) if extra else ""
        note = "  (small group: interval unreliable)" if n < 100 else ""
        print(f"  {g:<12}{n:>7}   {mu:.4f} [{lo:.4f},{hi:.4f}]    {prior[m].mean():>8.4f}   {d:+.4f} [{dlo:+.4f},{dhi:+.4f}]  {ex}{note}")


# ------------------------------------------------------------------ MUNIS test set
df = pd.read_csv(a.data, keep_default_na=False, na_values=[""])
if "is_hla" in df:
    df = df[df.is_hla.astype(str).str.lower().isin(["true", "1"])]
pos = df[df.label == 1]
zs = [np.load(f"{a.dir}/testall_{t}.npz", allow_pickle=False) for t in a.tags]
alleles = [str(x) for x in zs[0]["alleles"]]
peps = [str(x) for x in zs[0]["peptides"]]
for z in zs[1:]:
    assert [str(x) for x in z["peptides"]] == peps and [str(x) for x in z["alleles"]] == alleles
mrr = np.stack([z["mrr"] for z in zs]).mean(0)
print(f"seeds {a.tags}; test peptides {len(peps)}; alleles {len(alleles)}")

known = pos[pos.split.isin(["val", "test"])].groupby("pep").mhc.apply(lambda s: sorted(set(s))).to_dict()
n_known = np.array([len(known[p]) for p in peps])
assert (n_known == zs[0]["n_known"]).all(), "n_known differs from the saved arrays: known-allele definition differs"
prot = pos[pos.split == "test"].drop_duplicates("pep").set_index("pep").prot
cl = np.array([prot[p] for p in peps])
loc = np.array([locus_of(known[p]) for p in peps])

cnt = pos[pos.split == "train"].mhc.value_counts()
c = np.array([cnt.get(x, 0) for x in alleles], float)
order = np.lexsort((np.arange(len(alleles)), -c))
rank_of = np.empty(len(alleles), int)
rank_of[order] = np.arange(1, len(alleles) + 1)
aidx = {x: i for i, x in enumerate(alleles)}
prior = np.array([1.0 / min(rank_of[aidx[m]] for m in known[p]) for p in peps])
print(f"overall MRR: model {mrr.mean():.4f}, prior {prior.mean():.4f} (compare the prior with the value in Table 13)")

tr_share = {}
for g in set(loc):
    al = [x for x in alleles if re.match(r"HLA-([A-Z])", x).group(1) == g] if g != "multi-locus" else []
    tr_share[g] = (len(al), c[[aidx[x] for x in al]].sum() / c.sum() if al else float("nan"))
table("MUNIS test set, by locus of the known alleles (intervals: bootstrap over source proteins)",
      loc, mrr, prior, cl,
      extra=("alleles / share of train positives", lambda g: f"{tr_share[g][0]:>3} alleles, {100 * tr_share[g][1]:5.1f}% of train positives" if g != "multi-locus" else ""))
print("  Peptides per locus (all known alleles in one gene) and share of the test set:",
      {str(g): f"{int((loc == g).sum())} ({100 * (loc == g).mean():.1f}%)" for g in sorted(set(map(str, loc)))})

# ------------------------------------------------------------------ T-cell table
pairs = pd.read_csv(a.pairs, keep_default_na=False)
pairs["strict_b"] = pairs.strict.astype(str).str.lower().isin(["true", "1"])
for subset in ["all", "strict"]:
    sub = pairs if subset == "all" else pairs[pairs.strict_b]
    kn = sub.groupby("pep").allele.apply(lambda s: sorted(set(s))).to_dict()
    zz = [np.load(f"{a.tcell_dir}/tcell_{t}_pp.npz", allow_pickle=True) for t in a.tags]
    tp = [str(x) for x in zz[0][f"{subset}/pep"]]
    for z in zz[1:]:
        assert [str(x) for x in z[f"{subset}/pep"]] == tp
    assert set(tp) == set(kn)
    m = np.stack([z[f"{subset}/model/mrr"] for z in zz]).mean(0)
    pr = zz[0][f"{subset}/prior/mrr"]
    lc = np.array([locus_of(kn[p]) for p in tp])
    table(f"IEDB T-cell table, subset '{subset}' (n = {len(tp)}; intervals: bootstrap over peptides)", lc, m, pr, None)
print("\nNotes: a peptide counts in a locus group only if all its known alleles are in that gene; the prior is the training-count ranking;")
print("all values are lower bounds because untested alleles are not labelled.")