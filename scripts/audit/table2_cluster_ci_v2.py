"""Recompute Table 2: point estimates and 95% source-protein cluster-bootstrap intervals.
Methods: joint model, joint model + prior, allele prior and random ranking; weighted, multi-allele and single-allele
groups; 2,000 resamples of source proteins (seed 0), with the multi-allele share held at its true value. Ties among
joint-model scores are resolved by expected rank under random tie-breaking, estimated from 2,000 jitter draws on the
tied rows only (seed 12345); random ranking is the exact expectation. Setup (scores, known alleles, prior, clusters) is
read by exec() from table2_cluster_ci.py in this folder, up to the line 'pp = {"model"', so keep both files together.
Writes results/table2_cluster_ci.csv. Run from the repository root.
"""
import numpy as np, math, sys, pandas as pd
src = open("scripts/audit/table2_cluster_ci.py").read().split('pp = {"model"')[0]
exec(src)                                  # S, known, multi, w9, alpha, logprior, cid, G, per_peptide, A, n, rj
rr = np.random.default_rng(12345)
def expected_pp(M, R=2000):
    base = per_peptide(M, known)
    tied = np.where((np.diff(np.sort(M, axis=1), axis=1) == 0).any(1))[0]
    print(f"  rows with exactly tied scores: {len(tied)}")
    if len(tied) == 0: return base
    sub = M[tied].astype(np.float64); kn = [known[i] for i in tied]
    g = np.diff(np.sort(sub, axis=1), axis=1); g[g <= 0] = np.inf; gmin = g.min(1); gmin[~np.isfinite(gmin)] = 1.0
    acc = {k: np.zeros(len(tied)) for k in base}
    for _ in range(R):                       # random tie-breaking: jitter smaller than half the smallest real gap
        r = per_peptide(sub + rr.random(sub.shape) * 0.5 * gmin[:, None], kn)
        for k in acc: acc[k] += r[k]
    out = {k: v.copy() for k, v in base.items()}
    for k in acc: out[k][tied] = acc[k] / R
    return out
print("model (expected rank under random tie-breaking):")
pp = {"model": expected_pp(S), "model+prior": per_peptide(S + alpha * logprior[None, :], known),
      "freq_prior": per_peptide(np.tile(logprior, (n, 1)), known)}
srt = np.sort(logprior)[::-1]; ties_prior = int((np.diff(srt) == 0).sum())
print(f"freq_prior: {ties_prior} adjacent equal pairs among the sorted prior; ties among the top 10 alleles: {int((np.diff(srt[:10]) == 0).sum())}")
def rnd(k):
    c = math.comb(A, k)
    return {"mrr": sum(math.comb(A-1-r, k-1) / c / (r+1) for r in range(A-k+1)), "hit@1": 1 - math.comb(A-1, k)/c,
            "hit@5": 1 - math.comb(A-5, k)/c, "recall@1": 1/A, "recall@5": 5/A}
R_ = [rnd(len(k)) for k in known]
pp["random"] = {m: np.array([r[m] for r in R_]) for m in ("mrr", "hit@1", "hit@5", "recall@1", "recall@5")}
wt = np.where(multi, w9 / multi.sum(), (1 - w9) / (~multi).sum())
W = {"weighted": wt, "multi": multi.astype(float), "single": (~multi).astype(float)}
B = 2000; CIDX = np.random.default_rng(0).integers(0, G, size=(B, G))
def cci(x, w):
    sv = np.bincount(cid, weights=w * x, minlength=G); sw = np.bincount(cid, weights=w, minlength=G)
    bs = sv[CIDX].sum(1) / sw[CIDX].sum(1)
    return float((w * x).sum() / w.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
bi = np.where(multi)[0]; si = np.where(~multi)[0]; rg = np.random.default_rng(1)
bidx = rg.integers(0, len(bi), size=(B, len(bi))); sidx = rg.integers(0, len(si), size=(B, len(si)))
def pci(x):
    v = w9 * x[bi][bidx].mean(1) + (1 - w9) * x[si][sidx].mean(1); return np.percentile(v, 2.5), np.percentile(v, 97.5)
rows = []
for grp in W:
    for m in ("model", "model+prior", "freq_prior", "random"):
        for met in ("hit@1", "hit@5", "recall@5", "mrr"):
            rows.append((grp, m, met) + cci(pp[m][met], W[grp]))
    for ref in ("freq_prior", "model+prior"):
        for met in ("hit@1", "mrr"):
            rows.append((grp, f"diff_model_minus_{ref}", met) + cci(pp["model"][met] - pp[ref][met], W[grp]))
df = pd.DataFrame(rows, columns=["group", "method", "metric", "point", "lo", "hi"]); df.to_csv("results/table2_cluster_ci.csv", index=False)
names = {"model": "Joint model", "model+prior": "Joint model + prior", "freq_prior": "Allele prior", "random": "Random ranking"}
print("\nTABLE 2 (point estimate, 95% protein-cluster interval, 2000 resamples)   columns: Top-1 | Top-5 | Recall@5 | MRR")
for grp in W:
    for m in names:
        c = [df[(df.group == grp) & (df.method == m) & (df.metric == k)].iloc[0] for k in ("hit@1", "hit@5", "recall@5", "mrr")]
        print(f"{grp:8s} {names[m]:20s} " + " | ".join(f"{r.point:.3f} ({r.lo:.3f}-{r.hi:.3f})" for r in c))
print("\nPAIRED DIFFERENCES")
for r in df[df.method.str.startswith("diff")].itertuples():
    print(f"{r.group:8s} {r.method:34s} {r.metric:6s} {r.point:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})")
print("\nwidth ratio, protein-cluster / peptide bootstrap (weighted):")
for m, met in (("model", "mrr"), ("model+prior", "mrr"), ("freq_prior", "mrr"), ("model", "hit@1"), ("model+prior", "hit@1")):
    pt, lo, hi = cci(pp[m][met], W["weighted"]); a, b = pci(pp[m][met])
    print(f"  {m:12s} {met:6s} cluster {hi-lo:.4f}  peptide {b-a:.4f}  ratio {(hi-lo)/(b-a):.2f}")
