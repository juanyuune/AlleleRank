#!/usr/bin/env python3
"""Nearest-training-peptide baseline on the IEDB T-cell table (CPU only, no model, no GPU).

Same baseline as in similarity_audit.py (manuscript Section 3): for a query peptide, the score of allele a is
the sum over training positive peptides of the SAME length at Hamming distance d (1 <= d <= 2) that carry a, of 1/d;
ties, including every peptide with no neighbour, are broken by the allele's number of training positives (the
count prior).  Only training POSITIVE rows of the HLA training split are used; T-cell labels are used only to score.

Known alleles and subsets follow score_tcell.py: 'all' = every peptide of derived/tcell_test_peptides, known alleles
= all alleles of its pairs; 'strict' = peptides with at least one strict pair, known alleles = its strict pairs.
Metrics per peptide: reciprocal rank of the best-ranked known allele (MRR), top-1, top-5, top-10.
The 156-allele universe is the sorted HLA alleles of the train, val and test splits (as in score_tcell.py);
if --ref_npz exists its allele list is checked against it.

Output: <out>/tcell_nn_pp.npz (keys '<subset>/pep', '<subset>/nn/<metric>') and a printed summary with
95% peptide-bootstrap intervals and paired differences to the final model (mean over seeds, from the pp files).
Usage:
  python3.11 scripts/tcell_nn_baseline.py --ours full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 \
      | tee results/tcell/tcell_nn_baseline.txt
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--pairs", default="derived/tcell_test_pairs.csv")
ap.add_argument("--dir", default="results/tcell")
ap.add_argument("--ours", nargs="*", default=[], help="tags whose *_pp.npz are compared (mean over seeds)")
ap.add_argument("--ref_npz", default="results/rankscores_m500_prot.npz")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
MAX_D = 2
METRICS = ["mrr", "top1", "top5", "top10"]

df = pd.read_csv(a.data, keep_default_na=False, na_values=[""])
if "is_hla" in df:
    df = df[df.is_hla.astype(str).str.lower().isin(["true", "1"])]
alleles = sorted(set(df.mhc))
df = df[df.label == 1]
tr = df[df.split == "train"]
print("train positive rows", len(tr), "| unique train positive peptides", tr.pep.nunique(), "| alleles", len(alleles))
if os.path.exists(a.ref_npz):
    ref = [str(x) for x in np.load(a.ref_npz, allow_pickle=False)["alleles"]]
    print("allele list equals the ranking benchmark list:", ref == alleles)
aidx = {m: i for i, m in enumerate(alleles)}
prior = tr.groupby("mhc").size().reindex(alleles).fillna(0).values.astype(float)

tr_pep = tr.groupby("pep").mhc.apply(lambda s: sorted(set(s))).to_dict()
by_len = {}
for p in tr_pep:
    by_len.setdefault(len(p), []).append(p)
INDEX = {}
for L, plist in by_len.items():
    arr = np.frombuffer("".join(plist).encode(), dtype=np.uint8).reshape(len(plist), L)
    segs = []
    for b in np.array_split(np.arange(L), 3):
        keys = pd.Series(["".join(p[i] for i in b) for p in plist])
        segs.append((b, keys.groupby(keys).indices))
    INDEX[L] = (np.array(plist), arr, segs)


def neighbours(q):
    L = len(q)
    if L not in INDEX:
        return []
    plist, arr, segs = INDEX[L]
    cand = [d[k] for b, d in segs for k in ["".join(q[i] for i in b)] if k in d]
    if not cand:
        return []
    cand = np.unique(np.concatenate(cand))
    dist = (arr[cand] != np.frombuffer(q.encode(), dtype=np.uint8)).sum(axis=1)
    keep = (dist >= 1) & (dist <= MAX_D)
    return [(plist[c], int(d)) for c, d in zip(cand[keep], dist[keep])]


import re as _re
# allele-name normalisation copied from scripts/score_tcell.py (tc_norm), so both scripts match names identically
_ALLELE = _re.compile(r"HLA-([A-G])\*?\s*(\d{2,3})\s*:?\s*(\d{2,3})")


def tc_norm(x):
    x = str(x).strip(); m = _ALLELE.search(x)
    return f"HLA-{m.group(1)}{m.group(2)}{m.group(3)}" if m else x.upper().replace("*", "").replace(":", "").replace(" ", "")


n2raw = {tc_norm(x): x for x in alleles}
assert len(n2raw) == len(alleles), "two training alleles share a normalised name"
pairs = pd.read_csv(a.pairs, keep_default_na=False)
pairs["strict_b"] = pairs.strict.astype(str).str.lower().isin(["true", "1"])
pairs["allele_raw"] = pairs.allele.map(lambda x: n2raw.get(tc_norm(x)))
bad = sorted(set(pairs.allele[pairs.allele_raw.isna()]))
assert not bad, f"alleles outside the 156: {bad[:5]}"
pairs["allele"] = pairs["allele_raw"]
exact = sum(p in tr_pep for p in set(pairs.pep))
print(f"pairs {len(pairs)}, peptides {pairs.pep.nunique()}; T-cell peptides that equal a training positive (expected 0): {exact}")

rng = np.random.default_rng(a.seed)
out = {}
for subset in ["all", "strict"]:
    sub = pairs if subset == "all" else pairs[pairs.strict_b]
    known = sub.groupby("pep").allele.apply(lambda s: sorted(set(s))).to_dict()
    peps = sorted(known)
    rec = {m: [] for m in METRICS}
    nn_count = 0
    for p in peps:
        kn = [aidx[m] for m in known[p]]
        s = np.zeros(len(alleles))
        nb = neighbours(p)
        nn_count += bool(nb)
        for n_pep, d in nb:
            for m in tr_pep[n_pep]:
                s[aidx[m]] += 1.0 / d
        order = np.lexsort((-prior, -s))
        rank = np.empty(len(alleles), dtype=int)
        rank[order] = np.arange(1, len(alleles) + 1)
        best = min(rank[k] for k in kn)
        rec["mrr"].append(1.0 / best)
        rec["top1"].append(float(best <= 1))
        rec["top5"].append(float(best <= 5))
        rec["top10"].append(float(best <= 10))
    peps = np.array(peps)
    out[f"{subset}/pep"] = peps
    n = len(peps)
    idx = rng.integers(0, n, size=(a.boot, n))
    print(f"\n=== subset: {subset} (n = {n} peptides; {nn_count} = {100 * nn_count / n:.1f}% have a training neighbour within {MAX_D}) ===")
    ours = {}
    if a.ours:
        for k in METRICS:
            zs = []
            for t in a.ours:
                z = np.load(f"{a.dir}/tcell_{t}_pp.npz", allow_pickle=True)
                zp = z[f"{subset}/pep"]
                order_ = {p: i for i, p in enumerate(zp)}
                assert set(zp) == set(peps), "peptide sets differ"
                zs.append(z[f"{subset}/model/{k}"][[order_[p] for p in peps]])
            ours[k] = np.stack(zs).mean(0)
    for k in METRICS:
        v = np.array(rec[k])
        out[f"{subset}/nn/{k}"] = v
        bs = v[idx].mean(1)
        line = f"  nearest peptide {k:<6} {v.mean():.4f} [{np.percentile(bs, 2.5):.4f},{np.percentile(bs, 97.5):.4f}]"
        if ours:
            d = ours[k] - v
            bd = d[idx].mean(1)
            line += f"   | final model - nearest: {d.mean():+.4f} [{np.percentile(bd, 2.5):+.4f},{np.percentile(bd, 97.5):+.4f}]"
        print(line)
os.makedirs(a.dir, exist_ok=True)
np.savez(os.path.join(a.dir, "tcell_nn_pp.npz"), **out)
print("\nwrote", os.path.join(a.dir, "tcell_nn_pp.npz"))
print("Intervals resample peptides (no antigen accession); the paired differences use the mean of the given seeds.")