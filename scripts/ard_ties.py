"""Pilot: ARDisplay-I scores for 100 random test peptides, to check speed and ties (not a reported result).

Draws 100 MUNIS test peptides of 8-11 residues (random_state=0) from derived/netmhcpan_subsets_munis_test.csv, scores each against the
156 alleles of results/final/testall_full_noflank_rank_s0.npz with ARDisplay-I (expected in ~/tools/ardisplay-i), and prints the run time
and tie statistics. Writes results/ard_ties_sample_scores.npy and results/ard_ties_sample_meta.json. This pilot was run before the
rules of docs/ard_comparison_rules.md were applied to the 3,000-peptide sample. Run from the repository root, then scripts/ard_ties_mrr.py.
"""
import json, os, time, numpy as np, pandas as pd
from transformers import pipeline
P=os.path.expanduser("~/tools/ardisplay-i")
al=[str(a).replace("HLA-","") for a in np.load("results/final/testall_full_noflank_rank_s0.npz")["alleles"]]
d=pd.read_csv("derived/netmhcpan_subsets_munis_test.csv"); d=d[d.pep.str.len().between(8,11)]
peps=list(d.pep.sample(100,random_state=0))
pipe=pipeline(model=P,trust_remote_code=True)
t=time.time(); rows=[]
for p in peps:
    r=pipe([f"{a},{p}" for a in al]); rows.append([x["Presentation score"] for x in r])
S=np.array(rows); print("time %.0f s"%(time.time()-t), S.shape)
np.save("results/ard_ties_sample_scores.npy",S); json.dump({"peps":peps,"alleles":al},open("results/ard_ties_sample_meta.json","w"))
print("fraction of exact 0.0 scores: %.3f"%(S==0).mean())
nz=(S>0).sum(1); print("alleles with score>0 per peptide: min %d median %d max %d"%(nz.min(),np.median(nz),nz.max()))
print("peptides with no allele above 0:",int((nz==0).sum()),"| with >=2 alleles tied at the maximum:",int(((S==S.max(1,keepdims=True)).sum(1)>=2).sum()))
print("quantiles of nonzero scores:",np.round(np.quantile(S[S>0],[0.1,0.5,0.9]),3))
