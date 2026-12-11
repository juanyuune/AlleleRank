#!/usr/bin/env python
"""Train-test similarity audit and nearest-training-peptide baseline (CPU only, no model needed).

Why: the splits separate source proteins and exact peptide sequences but apply no sequence-similarity threshold
(manuscript Section 2.1), so a test peptide can have a near-identical training peptide from a related protein.
This script measures that, so the test MRR can be reported by train-test similarity.

Input : derived/el_train_dedup_split.csv  (columns mhc, pep, prot, label, left, right, is_hla, split, prot_has_pos)
Output: <out>/similarity_summary.txt, <out>/similarity_peptides.csv (one row per val/test positive peptide),
        and with --baseline 1 also <out>/baseline_nn_test.csv (per-peptide reciprocal rank of the baseline).

Distance = Hamming distance between peptides of the SAME length (substitutions only; no insertions or deletions).
Neighbours within 2 substitutions are found exactly with a pigeonhole index (3 segments; two mismatches cannot
touch all three, so at least one segment matches exactly).  Peptides with no neighbour within 2 get min_dist = 3 (">2").
Only train POSITIVE peptides are used as neighbours (the ranking models are trained on positives).

Baseline (--baseline 1): score of allele a for a query = sum over train neighbours n (distance d, 1 <= d <= max_d)
that carry allele a of 1/d; ties (including all peptides with no neighbour) are broken by the allele's number of
train positives (the dataset prior).  It uses train labels only; test labels are used only to evaluate it.
Known alleles of a peptide = alleles of its positive rows in val and test together (as in the ranking benchmark).
Weighted MRR uses the share of peptides with >= 2 known alleles among the evaluated peptides.
"""
import argparse, os, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--out", default="results/similarity_audit")
ap.add_argument("--max_d", type=int, default=2, help="largest Hamming distance searched (<= 2 with 3 segments)")
ap.add_argument("--baseline", type=int, default=0, help="1: also score the nearest-peptide baseline (uses val/test labels)")
ap.add_argument("--splits", nargs="+", default=["val", "test"])
ap.add_argument("--ref_npz", default="results/rankscores_m500_prot.npz", help="allele order of the ranking benchmark (156 alleles); falls back to all HLA alleles in the table")
a = ap.parse_args()
assert 1 <= a.max_d <= 2
os.makedirs(a.out, exist_ok=True)

df = pd.read_csv(a.data, keep_default_na=False, na_values=[""])
if "is_hla" in df:
    df = df[df.is_hla.astype(str).str.lower().isin(["true", "1"])]
ALL_ALLELES = sorted(set(df.mhc))
df = df[df.label == 1]
tr = df[df.split == "train"]
print("train positive rows", len(tr), "| unique train positive peptides", tr.pep.nunique())

# ---- index of train positive peptides, per length
tr_pep = tr.groupby("pep").mhc.apply(lambda s: sorted(set(s))).to_dict()
peps_by_len = {}
for p in tr_pep:
    peps_by_len.setdefault(len(p), []).append(p)
INDEX = {}
for L, plist in peps_by_len.items():
    arr = np.frombuffer("".join(plist).encode(), dtype=np.uint8).reshape(len(plist), L)
    bounds = np.array_split(np.arange(L), 3)
    segs = []
    for b in bounds:
        keys = pd.Series(["".join(p[i] for i in b) for p in plist])
        segs.append((b, keys.groupby(keys).indices))
    INDEX[L] = (np.array(plist), arr, segs)


def neighbours(q, max_d):
    """list of (train_peptide, distance) with 1 <= distance <= max_d, same length."""
    L = len(q)
    if L not in INDEX:
        return []
    plist, arr, segs = INDEX[L]
    cand = []
    for b, d in segs:
        k = "".join(q[i] for i in b)
        if k in d:
            cand.append(d[k])
    if not cand:
        return []
    cand = np.unique(np.concatenate(cand))
    qa = np.frombuffer(q.encode(), dtype=np.uint8)
    dist = (arr[cand] != qa).sum(axis=1)
    keep = (dist >= 1) & (dist <= max_d)
    return [(plist[c], int(d)) for c, d in zip(cand[keep], dist[keep])]


# ---- query peptides: positives of the chosen splits
q = df[df.split.isin(a.splits)]
rows = []
known = df[df.split.isin(["val", "test"])].groupby("pep").mhc.apply(lambda s: sorted(set(s))).to_dict()
exact = 0
for split in a.splits:
    peps = sorted(set(q[q.split == split].pep))
    for p in peps:
        nb = neighbours(p, a.max_d)
        md = min([d for _, d in nb], default=a.max_d + 1)
        rows.append((split, p, len(p), md, len(nb), len(known.get(p, []))))
        if p in tr_pep:
            exact += 1
res = pd.DataFrame(rows, columns=["split", "pep", "len", "min_dist", "n_neighbours", "n_known"])
res.to_csv(os.path.join(a.out, "similarity_peptides.csv"), index=False)
lines = [f"max_d {a.max_d}; train positive peptides {len(tr_pep)}; exact train matches among val/test queries (should be 0): {exact}"]
for split in a.splits:
    r = res[res.split == split]
    n = len(r)
    lines.append(f"\n{split}: {n} unique positive peptides")
    for d in range(1, a.max_d + 1):
        c = int((r.min_dist == d).sum())
        lines.append(f"   nearest train neighbour at distance {d}: {c} ({100 * c / n:.1f}%)")
    c = int((r.min_dist > a.max_d).sum())
    lines.append(f"   no train neighbour within {a.max_d}: {c} ({100 * c / n:.1f}%)")
    lines.append(f"   within {a.max_d}: {n - c} ({100 * (n - c) / n:.1f}%)")
print("\n".join(lines))
open(os.path.join(a.out, "similarity_summary.txt"), "w").write("\n".join(lines) + "\n")

# ---- baseline
if a.baseline:
    if os.path.exists(a.ref_npz):
        alleles = [str(x) for x in np.load(a.ref_npz, allow_pickle=False)["alleles"]]
        src = a.ref_npz
    else:
        alleles = ALL_ALLELES
        src = "all HLA alleles in the table"
    aidx = {m: i for i, m in enumerate(alleles)}
    prior = tr.groupby("mhc").size().reindex(alleles).fillna(0)
    pr = prior.values.astype(float)
    outside = sorted(set(m for p in known.values() for m in p) - set(alleles))
    print(f"baseline allele universe: {len(alleles)} alleles from {src}; {int((pr == 0).sum())} without training positives; "
          f"known alleles outside the universe: {len(outside)}")
    t = res[res.split == "test"]
    out = []
    for p, md in zip(t.pep, t.min_dist):
        kn = [aidx[m] for m in known[p] if m in aidx]
        if not kn:
            continue
        s = np.zeros(len(alleles))
        for n_pep, d in neighbours(p, a.max_d):
            for m in tr_pep[n_pep]:
                s[aidx[m]] += 1.0 / d
        order = np.lexsort((-pr, -s))          # primary: score, then prior
        rank = np.empty(len(alleles), dtype=int)
        rank[order] = np.arange(1, len(alleles) + 1)
        best = min(rank[k] for k in kn)
        out.append((p, len(kn), md, 1.0 / best, int(best == 1), int(best <= 5)))
    b = pd.DataFrame(out, columns=["pep", "n_known", "min_dist", "rr", "top1", "top5"])
    b.to_csv(os.path.join(a.out, "baseline_nn_test.csv"), index=False)
    multi = (b.n_known > 1)
    sh = multi.mean()
    f = lambda d: d.rr.mean() if len(d) else float("nan")
    wmrr = sh * f(b[multi]) + (1 - sh) * f(b[~multi])
    msg = [f"\nnearest-peptide baseline on {len(b)} test peptides ({len(alleles)} alleles); multi-allele share {sh:.3f}",
           f"   MRR unweighted {f(b):.4f} | weighted by multi share {wmrr:.4f} | single {f(b[~multi]):.4f} | multi {f(b[multi]):.4f}",
           f"   top1 {b.top1.mean():.4f}  top5 {b.top5.mean():.4f}"]
    for lab, sub in [("min_dist 1", b[b.min_dist == 1]), ("min_dist 2", b[b.min_dist == 2]), ("no neighbour", b[b.min_dist > a.max_d])]:
        msg.append(f"   {lab:13s}: n {len(sub):6d}  MRR {f(sub):.4f}")
    print("\n".join(msg))
    open(os.path.join(a.out, "similarity_summary.txt"), "a").write("\n".join(msg) + "\n")