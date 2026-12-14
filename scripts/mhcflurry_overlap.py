"""How much of the test split lies in the MHCflurry 2.0 training data?

Original overlap check (counted on the release of 23 October 2023 of the MHCflurry 2.0 downloads). Exact matches only.
Test peptides are the positive HLA peptides of the test split (31,959 peptides, 39,694 peptide-allele pairs).
Three tables are matched:
  mass_spec : curated_training_data.mass_spec.csv.bz2, pairs by the assigned allele
  affinity  : curated_training_data.affinity.csv.bz2, pairs by allele
  by_pmid   : ms.by_pmid.csv.bz2, class I rows; a pair counts as matched when the peptide occurs in a sample whose
              allele list (column hla) includes the allele
The union of the three gives the 89.9% of peptides and the 88.1% of pairs reported in the manuscript.
The post hoc held-out analysis (scripts/post_hoc/post_mhcflurry_heldout.py) uses the annotated by-sample table instead.

    python scripts/mhcflurry_overlap.py --mhcflurry_dir <folder> | tee results/final/mhcflurry_overlap.txt
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--mhcflurry_dir", required=True,
                help="folder with the MHCflurry 2.0 curated tables (the data_curated folder of the downloaded release)")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
args = ap.parse_args()
D = args.mhcflurry_dir.rstrip("/") + "/"
s = pd.read_csv(args.data, usecols=["mhc", "pep", "label", "is_hla", "split"])
t = s[(s.split == "test") & (s.label == 1) & (s.is_hla.astype(str) == "True")].copy()
t["pep"] = t.pep.str.upper()
peps = set(t.pep)
pairs = set(zip(t.mhc, t.pep))
print("test positive HLA peptides", len(peps), "(expect 31,959); pairs", len(pairs), "(expect 39,694)")

def norm(a):
    return a.replace("*", "")

ms = pd.read_csv(D + "curated_training_data.mass_spec.csv.bz2", usecols=["allele", "peptide"])
af = pd.read_csv(D + "curated_training_data.affinity.csv.bz2", usecols=["allele", "peptide"])
pm = pd.read_csv(D + "ms.by_pmid.csv.bz2", usecols=["peptide", "mhc_class", "hla", "format"])
pm = pm[pm.mhc_class == "I"]

def sets(df):
    df = df.assign(peptide=df.peptide.str.upper(), a=df.allele.map(norm))
    return set(df.peptide), set(zip(df.a, df.peptide))

ms_p, ms_pr = sets(ms)
af_p, af_pr = sets(af)
pm_p = set(pm.peptide.str.upper())
pm_pr = set()
for h, p in zip(pm.hla, pm.peptide.str.upper()):
    for a in str(h).split():
        pm_pr.add((norm(a), p))

def rep(name, P, PR):
    po = len(peps & P)
    pro = len(pairs & PR)
    print(f"{name:28s} peptides {po:6d} ({100*po/len(peps):5.1f}%)   pairs {pro:6d} ({100*pro/len(pairs):5.1f}%)")

rep("mass_spec (assigned alleles)", ms_p, ms_pr)
rep("affinity", af_p, af_pr)
rep("by_pmid samples (class I)", pm_p, pm_pr)
rep("union of the three", ms_p | af_p | pm_p, ms_pr | af_pr | pm_pr)
print("mass_spec rows", len(ms), "affinity rows", len(af), "by_pmid class I rows", len(pm))
