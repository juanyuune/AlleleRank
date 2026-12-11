"""Census of IEDB T-cell restriction records (class I, human, positive, 8-15 aa linear peptides).

Reads 7 of the 161 columns of the IEDB T-cell export in chunks (CPU only) and classifies each unique peptide by its
restriction records. Output of the 25 Nov 2026 run: results/tcell_restriction_census.txt

  python scripts/tcell_restriction_census.py | tee results/tcell_restriction_census.txt
"""
import re
from collections import defaultdict
import pandas as pd

TCELL = "data/tcell_full_v3.csv"
cols = {0: "assay", 10: "otype", 11: "pep", 43: "host", 122: "qual", 141: "mhc", 145: "cls"}
allele_re = re.compile(r"HLA-[A-Z]+\*?\s*\d{2,3}\s*:?\s*\d{2,3}")
aa_re = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{8,15}$")
flags = defaultdict(lambda: [0, 0, 0, 0, 0])   # allele-level I, low-res I, class II, other restriction, none
n_rows = n_pos = 0
for ch in pd.read_csv(TCELL, header=None, skiprows=2, usecols=list(cols), chunksize=200000,
                      low_memory=False, dtype=str):
    ch = ch.rename(columns=cols)
    n_rows += len(ch)
    ch = ch[(ch.otype == "Linear peptide") & ch.host.fillna("").str.contains("Homo sapiens")
            & ch.qual.fillna("").str.startswith("Positive") & ch.pep.fillna("").str.match(aa_re)]
    n_pos += len(ch)
    for pep, m, c in zip(ch.pep, ch.mhc.fillna(""), ch.cls.fillna("")):
        f = flags[pep]
        if m == "":
            f[4] = 1
        elif m.startswith("HLA-") and c.strip() == "I":
            if allele_re.search(m):
                f[0] = 1
            else:
                f[1] = 1
        elif c.strip() == "II":
            f[2] = 1
        else:
            f[3] = 1


def cnt(fn):
    return sum(1 for f in flags.values() if fn(f))


print("rows read", n_rows, "| positive human linear 8-15 aa assay rows", n_pos)
print("unique positive human peptides (8-15 aa):", len(flags))
print("  with >=1 allele-level class I HLA restriction:", cnt(lambda f: f[0]))
print("  no allele-level class I, but low-resolution class I restriction:", cnt(lambda f: not f[0] and f[1]))
print("  only class II restriction:", cnt(lambda f: not f[0] and not f[1] and f[2]))
print("  only other / non-HLA restriction:", cnt(lambda f: not f[0] and not f[1] and not f[2] and f[3]))
print("  NO restriction stated in any assay:", cnt(lambda f: not any(f[:4]) and f[4]))
ln = defaultdict(int)
for p, f in flags.items():
    if not any(f[:4]) and f[4]:
        ln[len(p)] += 1
print("no-restriction peptides by length:", dict(sorted(ln.items())))