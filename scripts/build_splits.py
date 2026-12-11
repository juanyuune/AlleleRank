"""Build the protein-disjoint train / validation / test split of the MUNIS eluted-ligand table.
Input : data/el_train.csv (MUNIS Mendeley Data release).  Run from the repository root.
Steps : normalise allele names (H-2- -> H2-, drop '*'); drop duplicate (allele, peptide) rows, keeping the positive label
        when labels conflict; flag HLA rows; assign each source protein to one of ten hash buckets (bucket 0 = test,
        1 = validation, the rest = train); drop validation/test rows whose peptide also occurs in train; flag proteins
        with at least one positive.
Output: derived/el_train_dedup_split.csv and results/splits_report.txt (row counts, conflicting labels, split x label
        tables, and the AUC of a peptide-length-only baseline on the test split).
"""
import os, numpy as np, pandas as pd
D = "data"
O = "derived"
R = "results"
os.makedirs(O, exist_ok=True)
out = open(f"{R}/splits_report.txt", "w")
def p(*a): print(*a, file=out)
def auc(y, s):
    r = pd.Series(s).rank().values
    y = pd.Series(y).values
    n1 = (y == 1).sum(); n0 = (y == 0).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

df = pd.read_csv(f"{D}/el_train.csv", usecols=["mhc","pep","prot","label","left","right"], keep_default_na=False, na_values=[""])
p("empty prot rows:", int(df.prot.isna().sum()), " empty left:", int(df.left.isna().sum()), " empty right:", int(df.right.isna().sum()))
df["mhc"] = df.mhc.str.replace("H-2-", "H2-", regex=False).str.replace("*", "", regex=False)
p("rows read", len(df))
g = df.groupby(["mhc","pep"]).label.nunique()
p("(allele,peptide) pairs with conflicting labels:", int((g > 1).sum()))
df = df.sort_values("label", ascending=False, kind="stable")
p("duplicate (allele,peptide) rows removed:", int(df.duplicated(["mhc","pep"]).sum()))
df = df.drop_duplicates(["mhc","pep"], keep="first").reset_index(drop=True)
df["is_hla"] = df.mhc.str.startswith("HLA-")

h = pd.util.hash_pandas_object(df.prot, index=False).values
fold = (h % 10).astype(int)
df["split"] = np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))
trpep = set(df.loc[df.split == "train", "pep"])
leak = (df.split != "train") & df.pep.isin(trpep)
p("val/test rows dropped because the peptide is also in train:", int(leak.sum()))
df = df[~leak].reset_index(drop=True)
df["prot_has_pos"] = df.prot.map(df.groupby("prot").label.max()).fillna(0).astype(int)

p("\n## split x label"); p(pd.crosstab(df.split, df.label).to_string())
p("\n## proteins per split", df.groupby("split").prot.nunique().to_dict())
p("\n## split x label x prot_has_pos")
p(pd.crosstab([df.split, df.prot_has_pos], df.label).to_string())
p("\n## fraction HLA rows per split", df.groupby("split").is_hla.mean().to_dict())

tr = df[df.split == "train"]; te = df[df.split == "test"].copy()
rate = tr.groupby(tr.pep.str.len()).label.mean()
te["s"] = te.pep.str.len().map(rate)
p("\n## length-only baseline on protein-disjoint test: AUC", auc(te.label, te.s),
  " prevalence", te.label.mean())
df.to_csv(f"{O}/el_train_dedup_split.csv", index=False)
out.close()
print("done")
