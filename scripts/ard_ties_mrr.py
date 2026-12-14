"""Pilot: MRR of ARDisplay-I and AlleleRank (seed 0) on the 100 pilot peptides under three tie rules (not a reported result).

Reads the output of scripts/ard_ties.py, results/final/testall_full_noflank_rank_s0.npz and the known alleles (label 1) in
results/final/preds_final_rank_s0.csv.gz. For each pilot peptide with a known allele it takes the reciprocal rank of the best-ranked
known allele, with ties resolved optimistically, pessimistically or by expected rank, and prints the means (unweighted, no intervals).
Run from the repository root.
"""
import json, numpy as np, pandas as pd
S=np.load("results/ard_ties_sample_scores.npy"); meta=json.load(open("results/ard_ties_sample_meta.json"))
peps=meta["peps"]; al=meta["alleles"]
z=np.load("results/final/testall_full_noflank_rank_s0.npz"); A=z["S"]; zp=list(z["peptides"]); zal=[str(a).replace("HLA-","") for a in z["alleles"]]
assert zal==al, "allele order differs"
ix={p:i for i,p in enumerate(zp)}; ai={a:i for i,a in enumerate(al)}
df=pd.read_csv("results/final/preds_final_rank_s0.csv.gz",usecols=["mhc","pep","label"]); df=df[df.label==1]
df["a"]=df.mhc.str.replace("HLA-",""); truth=df.groupby("pep").a.apply(set).to_dict()
def rr(sc,tidx,rule):
    s=sc[tidx].max(); gt=int((sc>s).sum()); eq=int((sc==s).sum())
    if rule=="optimistic": return 1/(gt+1)
    if rule=="pessimistic": return 1/(gt+eq)
    return float(np.mean([1/(gt+k) for k in range(1,eq+1)]))
res={"ard":{r:[] for r in("optimistic","expected","pessimistic")},"alleleRank":{r:[] for r in("optimistic","expected","pessimistic")}}
n=0; zero=0
for k,p in enumerate(peps):
    t=[ai[a] for a in truth.get(p,()) if a in ai]
    if not t or p not in ix: continue
    n+=1; zero+= S[k][t].max()==0
    for r in res["ard"]:
        res["ard"][r].append(rr(S[k],t,r)); res["alleleRank"][r].append(rr(A[ix[p]],t,r))
print("sampled peptides with a known test allele:",n,"of",len(peps),"| ARDisplay-I best known allele scored exactly 0:",int(zero))
for m in res: print(m,{r:round(float(np.mean(v)),3) for r,v in res[m].items()})
