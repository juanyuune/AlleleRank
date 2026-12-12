"""POST HOC. Test MRR by distance to the nearest training peptide, beyond two substitutions, plus nested peptides.

Table 4 stops at 'no neighbour within two substitutions' (88.7% of test peptides). Here, for ALL test peptides, the
minimum Hamming distance to any training POSITIVE peptide of the same length is computed exactly (one-hot matrix product, no
index), so the curve can be followed to 3, 4, 5 ... substitutions. Also reported: identity bins (1 - distance / length, ungapped,
same length only) and 'nested' peptides, i.e. a test peptide that contains a training peptide or is contained in one
(different length, at least 8 shared residues), which the same-length distance cannot see.

Checks printed first (must agree with the manuscript, Table 4): peptides at distance 1 = 982, 2 = 2,644, > 2 = 28,333, and
no exact match (distance 0). Training peptides = positive HLA rows of the train split, as in scripts/similarity_audit.py.

  python scripts/post_hoc/post_similarity_extended.py --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 \
      --save_csv results/final/post_similarity_extended.csv | tee results/final/post_similarity_extended.txt
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import Test

ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--chunk", type=int, default=300, help="test peptides per matrix product (memory: chunk x train peptides x 4 bytes)")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--save_csv", default="")
a = ap.parse_args()

T = Test(a.tags, a.outdir, a.data, a.seed, a.boot)
d = T.d
tr = sorted(set(d[(d.split == "train") & (d.label == 1)].pep))
print(f"training positive HLA peptides {len(tr)}; test peptides {T.n}; true multi-allele share {T.W:.3f}")
AA = "ACDEFGHIKLMNPQRSTVWY"
code = {c: i for i, c in enumerate(AA)}


def onehot(peps, L):
    x = np.zeros((len(peps), L * 20), dtype=np.float32)
    for r, p in enumerate(peps):
        for j, ch in enumerate(p):
            x[r, j * 20 + code[ch]] = 1.0
    return x


dist = np.full(T.n, 999, dtype=int)
test_by_len = {}
for i, p in enumerate(T.peps):
    test_by_len.setdefault(len(p), []).append(i)
for L, idx in sorted(test_by_len.items()):
    trL = [p for p in tr if len(p) == L]
    if not trL:
        continue
    B = onehot(trL, L).T.copy()
    for s in range(0, len(idx), a.chunk):
        ii = idx[s:s + a.chunk]
        A = onehot([T.peps[i] for i in ii], L)
        dist[ii] = L - np.rint((A @ B).max(axis=1)).astype(int)
    print(f"length {L}: {len(idx)} test peptides vs {len(trL)} training peptides done", flush=True)
length = np.array([len(p) for p in T.peps])
ident = 1.0 - dist / length
print(f"\nchecks (Table 4): distance 0 (exact match; must be 0): {(dist == 0).sum()} | 1: {(dist == 1).sum()} | 2: {(dist == 2).sum()} | >2: {(dist > 2).sum()}")

# nested peptides: contains / is contained in a training peptide of different length, via 8-mers
k8 = {}
for j, p in enumerate(tr):
    for s in range(len(p) - 7):
        k8.setdefault(p[s:s + 8], []).append(j)
nested = np.zeros(T.n, bool)
for i, p in enumerate(T.peps):
    cand = set()
    for s in range(len(p) - 7):
        cand.update(k8.get(p[s:s + 8], []))
    for j in cand:
        t = tr[j]
        if len(t) != len(p) and (t in p or p in t):
            nested[i] = True
            break
print(f"nested (different-length training peptide contains or is contained in the test peptide): {nested.sum()} ({100 * nested.mean():.1f}%)")

M, P = T.model["mrr"], T.prior["mrr"]


def row(label, m):
    if m.sum() < 30 or (m & T.multi).sum() < 3:
        print(f"{label:34s} n {int(m.sum()):6d}  too few peptides to report")
        return None
    print(f"{label:34s} n {int(m.sum()):6d} ({100 * m.mean():5.1f}%)  AlleleRank {T.fmt(M, m)}  count prior {T.fmt(P, m)}  diff {T.fmt(M - P, m, signed=True)}")
    return (label, int(m.sum()), T.ci(M, m)[0], T.ci(P, m)[0])


out = []
print("\nA. by exact minimum Hamming distance (same length)")
for lab, m in [("distance 1", dist == 1), ("distance 2", dist == 2), ("distance 3", dist == 3), ("distance 4", dist == 4), ("distance 5", dist == 5), ("distance >= 6", dist >= 6)]:
    out.append(row(lab, m))
print("\nB. cumulative: no training peptide of the same length within k substitutions (k = 2 is the last row of Table 4)")
for k in [0, 1, 2, 3, 4, 5]:
    out.append(row(f"no neighbour within {k}", dist > k))
print("\nC. by maximum identity to a same-length training peptide (1 - distance / length)")
for lab, m in [("identity >= 0.90", ident >= 0.9), ("0.80 <= identity < 0.90", (ident >= 0.8) & (ident < 0.9)),
               ("0.70 <= identity < 0.80", (ident >= 0.7) & (ident < 0.8)), ("0.60 <= identity < 0.70", (ident >= 0.6) & (ident < 0.7)),
               ("identity < 0.60", ident < 0.6)]:
    out.append(row(lab, m))
print("\nD. nested peptides (different length) and peptides with neither a close same-length nor a nested relative")
out.append(row("nested", nested))
out.append(row("not nested", ~nested))
out.append(row("no neighbour within 2 and not nested", (dist > 2) & ~nested))
out.append(row("no neighbour within 4 and not nested", (dist > 4) & ~nested))
if a.save_csv:
    pd.DataFrame({"pep": T.peps, "len": length, "min_hamming": dist, "identity": ident, "nested": nested,
                  "mrr_allelerank": M, "mrr_prior": P, "n_known": [len(k) for k in T.known]}).to_csv(a.save_csv, index=False)
print("\nPOST HOC. Distance is measured to training POSITIVE peptides only, substitutions only (no gaps). A model that learned")
print("peptide-allele motifs should not need close relatives; a falling curve would say it does. Every value is a lower bound.")
