#!/usr/bin/env python
"""Paired comparisons of final models on the SAME validation peptides (validation only, no test data).

Reads <outdir>/rescore_pp/<tag>_n<rank_n>.npz written by scripts/rank_eval.py
(columns: pep, n_known, mrr, top1, top5, recall5, and the same with _prior).

Comparisons (all paired over peptides, 95% percentile bootstrap, seed 0 of the bootstrap RNG):
  A  rank (mean of --rank_tags)           minus  pair-wise + prior (--pair_tag)      -> rule (iv)
  B  rank (mean of --rank_tags)           minus  pair-wise alone                    -> rule (v) for the loss
  C  each rank tag                        minus  pair-wise + prior (single seeds)
  D  prior effect: rank+prior minus rank (mean of --rank_tags)                      -> does the prior help?
  E  flanks minus no flanks: mean of --flank_tags minus mean of --noflank_tags
     (give the SAME seeds in both lists for a matched comparison), and per seed

Bootstrap resamples peptides only; it does NOT include seed-to-seed variation, so per-seed rows are printed too.
Optional --w_multi W: weight peptides so that multi-allele peptides (n_known > 1) carry total weight W
(for example the true share in the split); default is the unweighted mean over the sampled peptides.
"""
import argparse, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--rank_n", type=int, default=2000)
ap.add_argument("--rank_tags", nargs="+", required=True)
ap.add_argument("--pair_tags", nargs="+", required=True, help="pair-wise tags; several are averaged per peptide")
ap.add_argument("--flank_tags", nargs="*", default=[])
ap.add_argument("--noflank_tags", nargs="*", default=[])
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--w_multi", type=float, default=None)
ap.add_argument("--prot_table", default=None, help="derived/el_train_dedup_split.csv: resample SOURCE PROTEINS (cluster bootstrap) instead of peptides")
ap.add_argument("--equiv", type=float, default=0.01, help="equivalence bound for the flank comparison (E), in metric units")
a = ap.parse_args()

METRICS = ["mrr", "top1", "top5", "recall5"]


def load(tag):
    f = os.path.join(a.outdir, "rescore_pp", f"{tag}_n{a.rank_n}.npz")
    if not os.path.exists(f):
        sys.exit(f"missing {f}; run scripts/rank_eval.py --tags {tag} first")
    z = np.load(f, allow_pickle=False)
    return {k: z[k] for k in z.files}


D = {t: load(t) for t in set(a.rank_tags + a.pair_tags + a.flank_tags + a.noflank_tags)}
ref = D[a.pair_tags[0]]
for t, z in D.items():
    if len(z["pep"]) != len(ref["pep"]) or not np.array_equal(z["pep"], ref["pep"]):
        sys.exit(f"{t}: peptide list differs from {a.pair_tags[0]}; a paired comparison needs identical peptides")

n = len(ref["pep"])
multi = ref["n_known"] > 1
if a.w_multi is None:
    w = np.ones(n) / n
else:
    sh = multi.mean()
    w = np.where(multi, a.w_multi / sh, (1 - a.w_multi) / (1 - sh)) / n
print(f"{n} peptides, multi-allele share in sample {multi.mean():.3f}; "
      + ("unweighted mean" if a.w_multi is None else f"weighted so that multi share = {a.w_multi}"))
cid = None
if a.prot_table:
    import pandas as pd
    t = pd.read_csv(a.prot_table, usecols=["pep", "prot", "label", "split", "is_hla"], keep_default_na=False, na_values=[""])
    t = t[t.is_hla.astype(str).str.lower().isin(["true", "1"]) & (t.label == 1) & t.split.isin(["val", "test"])]
    pp = t.groupby("pep").prot.agg(lambda s: s.value_counts().index[0])   # most frequent source protein per peptide
    prot = pd.Series(ref["pep"]).map(pp)
    if prot.isna().any():
        sys.exit(f"{int(prot.isna().sum())} peptides have no source protein in {a.prot_table}")
    cid = pd.factorize(prot)[0]
    print(f"cluster bootstrap: {len(set(cid))} source proteins for {n} peptides (largest cluster {np.bincount(cid).max()})")
rng = np.random.default_rng(0)
IDX = rng.integers(0, n, size=(a.boot, n))
if cid is not None:
    G = int(cid.max()) + 1
    CIDX = rng.integers(0, G, size=(a.boot, G))
    SW = np.bincount(cid, weights=w, minlength=G)


def ci(v):
    m = float((w * v).sum())
    if cid is not None:                      # cluster bootstrap over source proteins
        sv = np.bincount(cid, weights=w * v, minlength=G)
        bs = sv[CIDX].sum(axis=1) / SW[CIDX].sum(axis=1)
    else:                                    # peptide bootstrap
        bs = (w[IDX] * v[IDX]).sum(axis=1) / w[IDX].sum(axis=1)
    return m, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mean_of(tags, key):
    return np.mean([D[t][key] for t in tags], axis=0)


def show(title, x, y, equiv=None):
    print(f"\n{title}")
    for m in x:
        d = x[m] - y[m]
        mean, lo, hi = ci(d)
        flag = "above 0" if lo > 0 else ("below 0" if hi < 0 else "includes 0")
        if equiv is not None:
            flag += "; inside +-%.3f" % equiv if (lo > -equiv and hi < equiv) else "; NOT inside +-%.3f" % equiv
        print(f"   {m:>8}: {mean:+.4f} ({lo:+.4f} to {hi:+.4f})  [{flag}]")


def pack(tags, suffix=""):
    return {m: mean_of(tags, m + suffix) for m in METRICS}


rank = pack(a.rank_tags)
rank_p = pack(a.rank_tags, "_prior")
pair = pack(a.pair_tags)
pair_p = pack(a.pair_tags, "_prior")

print("\nlevels (mean, 95% CI over peptides)")
for name, v in [("rank, mean of seeds " + ",".join(a.rank_tags), rank), ("rank + prior", rank_p),
                ("pair-wise, mean of seeds " + ",".join(a.pair_tags), pair), ("pair-wise + prior", pair_p)]:
    print(f"  {name}")
    for m in METRICS:
        mean, lo, hi = ci(v[m])
        print(f"     {m:>8}: {mean:.4f} ({lo:.4f}-{hi:.4f})")

show("A  rank (mean of seeds) minus pair-wise + prior (mean of seeds)   [rule (iv)]", rank, pair_p)
show("B  rank (mean of seeds) minus pair-wise alone     [loss effect]", rank, pair)
for t in a.rank_tags:
    show(f"C  {t} minus pair-wise + prior (mean of seeds)", {m: D[t][m] for m in METRICS}, pair_p)
if len(a.pair_tags) > 1:
    for pt in a.pair_tags:
        show(f"C' rank (mean of seeds) minus {pt} + prior", rank, {m: D[pt][m + "_prior"] for m in METRICS})
show("D  rank + prior minus rank (mean of seeds)  [negative = prior hurts]", rank_p, rank)

if a.flank_tags and a.noflank_tags:
    show("E  flanks (mean of " + ",".join(a.flank_tags) + ") minus no flanks (mean of "
         + ",".join(a.noflank_tags) + ")  [positive = flanks help]",
         pack(a.flank_tags), pack(a.noflank_tags), equiv=a.equiv)
    if len(a.flank_tags) == len(a.noflank_tags):
        for f, nf in zip(a.flank_tags, a.noflank_tags):
            show(f"E' {f} minus {nf}", {m: D[f][m] for m in METRICS}, {m: D[nf][m] for m in METRICS}, equiv=a.equiv)
print("\nNote: intervals reflect " + ("source-protein" if cid is not None else "peptide") + " sampling only, not seed-to-seed variation; seeds differ by about 0.01-0.02 MRR.")