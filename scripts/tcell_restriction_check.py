"""Census of HLA restriction detail in the IEDB T-cell table (data/tcell_full_v3.csv).
Keeps linear peptides of 8-15 residues from human hosts with a positive result and MHC class I, then counts unique
peptides with an allele-level restriction, with a coarse restriction only, and with none, and prints the most common
coarse restriction strings. Columns are read by position (IEDB export layout, two header rows).
"""
import re, collections, pandas as pd
C={10:"otype",11:"pep",43:"host",122:"qual",141:"mhc",145:"cls"}
AA=re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{8,15}$")
AL=r"HLA-[A-G]\*?\s*\d{2,3}\s*:?\s*\d{2,3}"
lvl=collections.defaultdict(lambda:[0,0]); ex=collections.Counter()
for ch in pd.read_csv("data/tcell_full_v3.csv",header=None,skiprows=2,usecols=list(C),chunksize=200000,low_memory=False,dtype=str):
    ch=ch.rename(columns=C)
    ch=ch[(ch.otype=="Linear peptide")&ch.host.fillna("").str.contains("Homo sapiens")&ch.qual.fillna("").str.startswith("Positive")&(ch.cls.fillna("").str.strip()=="I")&ch.pep.fillna("").str.match(AA)]
    m=ch.mhc.fillna("")
    a=m.str.contains(AL); c=(~a)&(m.str.strip()!="")
    for p,x,y in zip(ch.pep,a,c):
        lvl[p][0]|=int(x); lvl[p][1]|=int(y)
    ex.update(m[c].str.strip().head(2000))
n=len(lvl); al=sum(v[0] for v in lvl.values())
co=sum(1 for v in lvl.values() if not v[0] and v[1])
print("unique peptides",n,"| allele-level",al,"| coarse only",co,"| none",n-al-co)
print("no allele-level (coarse+none)",n-al,round(100*(n-al)/n,1),"%")
print(ex.most_common(8))
