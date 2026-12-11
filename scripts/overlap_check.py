"""Overlap between IEDB positive HLA class I ligands and the MUNIS training data.
Reads data/mhc_ligand_full.csv (IEDB export of 18 November 2026) by COLUMN POSITION (peptide 11, method 90, qualitative
94, allele 107; two header rows) - re-check the indices if the IEDB export layout changes. Keeps peptides of 8-15
residues with an allele-level HLA-A/B/C label and a qualitative 'Positive' result, then prints, for all positive assays
and for mass-spectrometry assays, how many unique peptides occur in the MUNIS training rows, training positives and
training + test positives.
"""
import pandas as pd
PEP=r"[ACDEFGHIKLMNPQRSTVWY]{8,15}"; AL=r"HLA-[ABC]\*\d{2,3}:\d{2,3}"
nm={11:"pep",90:"method",94:"qual",107:"mhc"}; ix=sorted(nm)
rd=pd.read_csv("data/mhc_ligand_full.csv",header=None,skiprows=2,usecols=ix,names=[nm[i] for i in ix],dtype=str,keep_default_na=False,chunksize=300000,encoding_errors="replace")
d=pd.concat([c[c.pep.str.fullmatch(PEP)&c.mhc.str.fullmatch(AL)&c.qual.str.startswith("Positive")] for c in rd])
tr=pd.read_csv("data/el_train.csv",usecols=["pep","label"]); te=pd.read_csv("data/el_test.csv",usecols=["pep","label"])
S={"train all rows":set(tr.pep),"train positives":set(tr.pep[tr.label==1]),"train+test positives":set(tr.pep[tr.label==1])|set(te.pep[te.label==1])}
print(d.method.value_counts().head(8))
ms=d[d.method.str.contains("mass spec",case=False)]
for nme,x in (("all positive assays",d),("mass-spec positives",ms)):
    u=set(x.pep); print(nme,"unique peptides",len(u))
    for k,s in S.items(): print("  in",k,len(u&s),round(100*len(u&s)/len(u),1),"%")
