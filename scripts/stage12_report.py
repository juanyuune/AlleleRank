#!/usr/bin/env python3
"""Stage 1-2 report: dataset counts, split construction, cross-split overlap, ground-truth stats,
per-allele supplementary table, and the other MUNIS test files. Reads derived/el_train_dedup_split.csv and data/*.csv.
Never modifies raw data. Writes results/stage12_report.txt, results/supp_alleles.csv, results/split_overlap_peptides.csv."""
import argparse, os, re, importlib.util
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--derived", default="derived/el_train_dedup_split.csv")
ap.add_argument("--data_dir", default="data")
ap.add_argument("--seqs", default="munis_code/seqs.py")
ap.add_argument("--outdir", default="results")
ap.add_argument("--test_files", default="el_test,flu_a02_test,flu_a11_a_test,flu_a11_b_test,flu_a24_a_test,flu_a24_b_test,hiv_test,elispot_test,stability_test")
args = ap.parse_args()
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)

d = pd.read_csv(args.derived, keep_default_na=False, na_values=[""])
d["is_hla"] = d.is_hla.astype(str).eq("True")
d["left"] = d["left"].fillna("").astype(str); d["right"] = d["right"].fillna("").astype(str)
P("# A. Splits (all alleles, then HLA only)")
def split_table(x):
    rows = []
    for s in ["train", "val", "test"]:
        g = x[x.split == s]
        rows.append({"split": s, "pairs": len(g), "positives": int(g.label.sum()), "negatives": int((g.label == 0).sum()),
                     "prevalence": round(g.label.mean(), 4) if len(g) else np.nan, "unique_peptides": g.pep.nunique(),
                     "unique_pos_peptides": g[g.label == 1].pep.nunique(), "source_proteins": g.prot.nunique(), "alleles": g.mhc.nunique()})
    return pd.DataFrame(rows)
P(split_table(d).to_string(index=False)); P("HLA only:"); P(split_table(d[d.is_hla]).to_string(index=False))
P("non-HLA rows:", int((~d.is_hla).sum()), "| non-HLA alleles:", sorted(d[~d.is_hla].mhc.unique())[:20])

P("\n# B. Cross-split overlap (the 718 question)")
pep_splits = d.groupby("pep").split.agg(lambda s: tuple(sorted(set(s))))
multi = pep_splits[pep_splits.map(len) > 1]
P("peptides in more than one split (any label):", len(multi)); P(multi.value_counts().to_string())
pos = d[d.label == 1]
ps = pos.groupby("pep").split.agg(lambda s: tuple(sorted(set(s)))); pm = ps[ps.map(len) > 1]
P("positive peptides in more than one split:", len(pm)); P(pm.value_counts().to_string())
pair_splits = d.groupby(["mhc", "pep"]).split.nunique()
P("(allele, peptide) pairs in more than one split:", int((pair_splits > 1).sum()))
ex = d[d.pep.isin(pm.index)].sort_values(["pep", "split"])[["pep", "mhc", "label", "split", "prot"]]
os.makedirs(args.outdir, exist_ok=True); ex.head(2000).to_csv(f"{args.outdir}/split_overlap_peptides.csv", index=False)
P("example rows saved to split_overlap_peptides.csv (first 2000)")
if len(pm):
    same_allele = ex.groupby(["pep", "mhc"]).split.nunique()
    P("of those, same (peptide, allele) in several splits:", int((same_allele > 1).sum()),
      "| different allele in the other split:", int((same_allele == 1).sum()))
    P("share of such peptides whose rows come from different source proteins:",
      round(float((ex.groupby("pep").prot.nunique() > 1).mean()), 3))

P("\n# C. Ground truth (HLA positives): alleles per peptide, by split")
hp = pos[pos.is_hla]
for s in ["train", "val", "test"]:
    n = hp[hp.split == s].groupby("pep").mhc.nunique()
    P(s, "| peptides", len(n), "| 1 allele", int((n == 1).sum()), "| 2", int((n == 2).sum()), "| 3+", int((n >= 3).sum()),
      "| mean", round(float(n.mean()), 3) if len(n) else "-", "| max", int(n.max()) if len(n) else "-")

P("\n# D. Alleles (supplementary table + locus summary)")
def locus(a):
    m = re.match(r"HLA-([A-Z]+)\d", a); return m.group(1) if m else "non-HLA"
t = d.groupby(["mhc", "split", "label"]).size().unstack(["split", "label"], fill_value=0)
t.columns = [f"{s}_{'pos' if l == 1 else 'neg'}" for s, l in t.columns]
for c in ["train_pos", "train_neg", "val_pos", "val_neg", "test_pos", "test_neg"]:
    if c not in t: t[c] = 0
t = t[["train_pos", "train_neg", "val_pos", "val_neg", "test_pos", "test_neg"]].reset_index()
t.insert(1, "locus", t.mhc.map(locus))
sp = hp.groupby("mhc").pep.nunique().rename("positive_peptides_hla")
t = t.merge(sp, on="mhc", how="left").fillna({"positive_peptides_hla": 0})
t.sort_values("train_pos", ascending=False).to_csv(f"{args.outdir}/supp_alleles.csv", index=False)
P("alleles:", len(t), "| by locus:", t.locus.value_counts().to_dict())
P("alleles with 0 train positives:", t[t.train_pos == 0].mhc.tolist())
P("alleles with <10 train positives:", t[t.train_pos < 10].mhc.tolist())
P("candidate set used by rank_alleles.py: HLA alleles with a sequence in", args.seqs)
if os.path.exists(args.seqs):
    spec = importlib.util.spec_from_file_location("seqs", args.seqs); sq = importlib.util.module_from_spec(spec); spec.loader.exec_module(sq)
    hl = set(d[d.is_hla].mhc.unique()); P("HLA alleles in data:", len(hl), "| with a sequence:", len(hl & set(sq.SEQUENCES)),
                                          "| sequences in seqs.py:", len(sq.SEQUENCES))

P("\n# E. Other MUNIS test files (leakage check vs the training table)")
tr_pep = set(d[d.split == "train"].pep); all_pep = set(d.pep); tr_all = set(d[d.split == "train"].mhc)
norm = lambda s: s.str.replace("H-2-", "H2-", regex=False).str.replace("*", "", regex=False)
for f in args.test_files.split(","):
    p = f"{args.data_dir}/{f}.csv"
    if not os.path.exists(p): P(f, "missing"); continue
    x = pd.read_csv(p, keep_default_na=False, na_values=[""]); x = x.drop(columns=[c for c in x.columns if c.startswith("Unnamed")])
    x["mhc"] = norm(x.mhc.astype(str)); x["pep"] = x.pep.astype(str)
    r = {"rows": len(x), "cols": list(x.columns), "alleles": x.mhc.nunique(), "peptides": x.pep.nunique(),
         "pep_in_train": round(float(x.pep.isin(tr_pep).mean()), 4), "pep_in_any_split": round(float(x.pep.isin(all_pep).mean()), 4),
         "alleles_not_in_train": sorted(set(x.mhc) - tr_all)[:10]}
    for c in ["label", "immunogenic", "count"]:
        if c in x and x[c].nunique() <= 6: r[f"{c}_values"] = x[c].value_counts().to_dict()
    for c in ["frequency", "count", "label"]:
        if c in x and pd.api.types.is_numeric_dtype(x[c]) and x[c].nunique() > 6: r[f"{c}_range"] = [float(x[c].min()), float(x[c].max())]
    P(f, r)
open(f"{args.outdir}/stage12_report.txt", "w").write("\n".join(out))
P("\nwritten:", f"{args.outdir}/stage12_report.txt, supp_alleles.csv, split_overlap_peptides.csv")