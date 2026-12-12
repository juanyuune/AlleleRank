"""POST HOC. AlleleRank versus MHCflurry 2.0 on the test peptides that are NOT in MHCflurry's curated training data.

Why: MHCflurry's training data contain most MUNIS test peptides (manuscript Section 3.2), so the main comparison is not a
held-out comparison for MHCflurry. Here the comparison is repeated on the peptides that MHCflurry did not train on.

Inputs
  --tables NAME=PATH ...  the MHCflurry curated training tables you already used for the overlap counts (csv or csv.bz2),
                          for example ms=...  aff=...  sample=...  Each needs a peptide column named 'peptide' (case does not
                          matter); an 'allele' column is used, if present, only to reproduce the pair-level overlap.
  --mhc results/final/testall_mhcflurry.npz  (keys peptides, alleles, S)
  --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2   (results/final/testall_<tag>.npz)
Output: printed (use tee). Subsets: all; not in table NAME (for each table); not in ANY table (strictest, primary).
Weighting: share='true' keeps the multi-allele share at the test-set value (rule i); share='own' is a plain mean inside
the subset. A subset chosen by overlap is not a random sample, so read both. Intervals: cluster bootstrap over source proteins.
Check first: the overlap shares printed here must match the manuscript (83.0% of test peptides in the mass-spectrometry
table; 80.7% of pairs; 89.9% of peptides with the other two tables; the 88.1% of pairs comes from scripts/mhcflurry_overlap.py, which matches the by-sample table by sample alleles). If they do not, stop and find out why.

  python scripts/post_hoc/post_mhcflurry_heldout.py --tables ms=PATH aff=PATH sample=PATH \
      --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 | tee results/final/post_mhcflurry_heldout.txt
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import Test, metrics, norm_allele

ap = argparse.ArgumentParser()
ap.add_argument("--tables", nargs="+", required=True, help="NAME=PATH, one per MHCflurry training table")
ap.add_argument("--mhc", default="results/final/testall_mhcflurry.npz")
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--save_csv", default="")
ap.add_argument("--filter", default="", help="COL=VAL: keep only rows with COL == VAL in every table that has COL (e.g. mhc_class=I)")
a = ap.parse_args()

T = Test(a.tags, a.outdir, a.data, a.seed, a.boot)
z = np.load(a.mhc, allow_pickle=False)
if [str(x) for x in z["peptides"]] != T.peps or [str(x) for x in z["alleles"]] != T.alleles:
    sys.exit("MHCflurry file: peptides or alleles differ from the AlleleRank files")
mhcf = metrics(z["S"].astype(np.float64), T.known)

pepset = set(T.peps)
in_tab, pair_share = {}, {}
for spec in a.tables:
    name, path = spec.split("=", 1)
    df = pd.read_csv(path, low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    if "peptide" not in cols:
        sys.exit(f"{path}: no 'peptide' column; columns are {list(df.columns)[:15]}")
    if a.filter:
        fc, fv = a.filter.split("=", 1)
        if fc.lower() in cols:
            n0 = len(df)
            df = df[df[cols[fc.lower()]].astype(str) == fv]
            print(f"table {name}: filter {a.filter} kept {len(df)} of {n0} rows")
    pc = df[cols["peptide"]].astype(str)
    hit = set(pc[pc.isin(pepset)])
    in_tab[name] = np.array([p in hit for p in T.peps])
    line = f"table {name:8s} rows {len(df):9d} | test peptides in table {in_tab[name].sum():6d} ({100 * in_tab[name].mean():.1f}%)"
    if "allele" in cols:
        sub = df[pc.isin(pepset)]
        pairs = set(zip(sub[cols["peptide"]].astype(str), sub[cols["allele"]].map(norm_allele)))
        tot = hits = 0
        # pairs of the test split itself (39,694 in the manuscript); T.known_names also holds val-split labels (40,741)
        tp = T.d[(T.d.split == "test") & (T.d.label == 1)][["pep", "mhc"]].drop_duplicates()
        for p, al in zip(tp.pep, tp.mhc):
            tot += 1
            hits += (p, norm_allele(al)) in pairs
        line += f" | test peptide-allele pairs in table {hits}/{tot} ({100 * hits / tot:.1f}%)"
    print(line)
any_tab = np.any(list(in_tab.values()), axis=0)
print(f"test peptides in ANY table: {any_tab.sum()} ({100 * any_tab.mean():.1f}%); in none: {(~any_tab).sum()} ({100 * (~any_tab).mean():.1f}%)")
print(f"{T.n} test peptides, true multi-allele share {T.W:.3f}; {len(set(T.prot))} source proteins; "
      f"AlleleRank = mean of {len(a.tags)} seeds; intervals resample source proteins and omit seed variance\n")

subsets = [("all test peptides", np.ones(T.n, bool))]
for name, m in in_tab.items():
    subsets.append((f"not in table '{name}'", ~m))
subsets.append(("not in ANY table (primary)", ~any_tab))
rows = []
for share in ["true", "own"]:
    print(f"=== weighting: {'multi-allele share fixed at the test-set value' if share == 'true' else 'plain mean inside the subset'} ===")
    for lab, m in subsets:
        n, nm = int(m.sum()), int((m & T.multi).sum())
        if n < 50 or nm < 5:
            print(f"{lab}: n {n}, multi {nm}: too few peptides to report")
            continue
        print(f"{lab}: n {n} (multi-allele {nm}, own share {nm / n:.3f}; source proteins {len(set(T.prot[m]))})")
        for name, v in [("AlleleRank", T.model["mrr"]), ("MHCflurry 2.0", mhcf["mrr"]), ("count prior", T.prior["mrr"])]:
            print(f"    MRR {name:14s} {T.fmt(v, m, share)}")
        d1 = T.fmt(T.model["mrr"] - mhcf["mrr"], m, share, signed=True)
        d2 = T.fmt(T.model["mrr"] - T.prior["mrr"], m, share, signed=True)
        print(f"    AlleleRank - MHCflurry   {d1}\n    AlleleRank - count prior {d2}")
        print(f"    top-1  AlleleRank {T.ci(T.model['hit1'], m, share)[0]:.3f}   MHCflurry {T.ci(mhcf['hit1'], m, share)[0]:.3f}")
        rows.append((share, lab, n, nm, T.ci(T.model["mrr"], m, share)[0], T.ci(mhcf["mrr"], m, share)[0], T.ci(T.prior["mrr"], m, share)[0]))
if a.save_csv:
    pd.DataFrame(rows, columns=["share", "subset", "n", "n_multi", "mrr_allelerank", "mrr_mhcflurry", "mrr_prior"]).to_csv(a.save_csv, index=False)
print("\nPOST HOC: made after the AlleleRank test results were known. The subset is defined by MHCflurry's training data, not by")
print("anything about AlleleRank. Report whatever it shows. Every value is a lower bound (an allele without a label is untested).")
