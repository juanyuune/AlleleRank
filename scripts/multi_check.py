"""Count HLA peptides with more than one positive allele in data/el_train.csv.
Prints the number of positive HLA peptides, how many carry two or more alleles, the distribution of allele counts,
the locus combinations of the multi-allele peptides and the most common allele sets. Source of the multi-allele
counts quoted in the manuscript. Run from the repository root.
"""
import pandas as pd
d=pd.read_csv("data/el_train.csv",usecols=["mhc","pep","label"])
d=d[(d.label==1)&d.mhc.str.startswith("HLA-")]
g=d.groupby("pep").mhc.agg(lambda s:tuple(sorted(set(s))))
n=g.map(len); print("peptides",len(g),"multi-allele",int((n>1).sum()))
print(n.value_counts().sort_index().head(12))
loc=g.map(lambda t:"".join(sorted(set(a[4] for a in t))))
print(loc[n>1].value_counts().head(8))
print(g[n>1].value_counts().head(6))
print(g[n>=4].value_counts().head(4))
