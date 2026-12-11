"""Setup for the Table 2 recomputation: loads the saved joint-model scores of the 3,000-peptide sample
(results/rankscores_m500_prot.npz, results/rank_m500_prot.json), the training-count prior, the known alleles and the
source-protein clusters, and defines per_peptide(). table2_cluster_ci_v2.py executes this file up to the line
'pp = {"model"', so keep both together. Run alone it also checks the plain-argsort metrics against the saved JSON and
stops if they differ by more than 0.0025 (a tie-order effect, handled in v2).
"""
import numpy as np, pandas as pd, json, math, sys
z = np.load("results/rankscores_m500_prot.npz", allow_pickle=True)
S = z["S"].astype(np.float64); peps = [str(p) for p in z["peptides"]]; alleles = [str(a) for a in z["alleles"]]
rj = json.load(open("results/rank_m500_prot.json")); alpha = float(rj["alpha"]); w9 = float(rj["multi_share_in_split"])
d = pd.read_csv("derived/el_train_dedup_split.csv", keep_default_na=False, na_values=[""])
aidx = {a: j for j, a in enumerate(alleles)}; A = len(alleles); n = len(peps)
prior = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(alleles).fillna(0).values
logprior = np.log(prior + 1.0)
known_src = d[(d.label == 1) & d.split.isin(["val", "test"])]
ka = known_src.groupby("pep").mhc.apply(lambda s: set(aidx[a] for a in s if a in aidx))
known = [ka[p] for p in peps]
multi = np.array([len(k) >= 2 for k in known])
print(f"alpha {alpha}, multi share {w9:.5f}, sample {n}: {multi.sum()} multi, {(~multi).sum()} single")
tp = d[(d.split == "test") & (d.label == 1)].groupby("pep").prot.agg(lambda s: s.value_counts().index[0])
prots = pd.Series(peps).map(tp)
if prots.isna().any(): sys.exit("peptides without a source protein")
cid = pd.factorize(prots)[0]; G = int(cid.max()) + 1
print(f"{G} source proteins among {n} peptides (mean {n/G:.2f} peptides per protein)")

def per_peptide(S, known, ks=(1, 5)):                      # same code as scripts/rank_alleles.py
    order = np.argsort(-S, axis=1)
    rank_of = np.empty_like(order); rows = np.arange(S.shape[0])[:, None]
    rank_of[rows, order] = np.arange(S.shape[1])[None, :]
    best = np.array([rank_of[i, list(c)].min() for i, c in enumerate(known)])
    out = {"mrr": 1.0 / (best + 1)}
    for k in ks:
        out[f"hit@{k}"] = (best < k).astype(float)
        out[f"recall@{k}"] = np.array([np.mean(rank_of[i, list(c)] < k) for i, c in enumerate(known)])
    return out
pp = {"model": per_peptide(S, known), "model+prior": per_peptide(S + alpha * logprior[None, :], known),
      "freq_prior": per_peptide(np.tile(logprior, (n, 1)), known)}
def rnd(k):                                                  # exact expectation of random ranking with k known alleles
    c = math.comb(A, k)
    mrr = sum(math.comb(A - 1 - r, k - 1) / c / (r + 1) for r in range(A - k + 1))
    return {"mrr": mrr, "hit@1": 1 - math.comb(A - 1, k) / c, "hit@5": 1 - math.comb(A - 5, k) / c, "recall@1": 1 / A, "recall@5": 5 / A}
R = [rnd(len(k)) for k in known]
pp["random"] = {m: np.array([r[m] for r in R]) for m in ("mrr", "hit@1", "hit@5", "recall@1", "recall@5")}

wt = np.where(multi, w9 / multi.sum(), (1 - w9) / (~multi).sum())
W = {"weighted": wt, "multi": multi.astype(float), "single": (~multi).astype(float)}
B = 2000; rng = np.random.default_rng(0); CIDX = rng.integers(0, G, size=(B, G))
def cci(x, w):
    sv = np.bincount(cid, weights=w * x, minlength=G); sw = np.bincount(cid, weights=w, minlength=G)
    bs = sv[CIDX].sum(1) / sw[CIDX].sum(1)
    return float((w * x).sum() / w.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

# 1) reproduce the JSON (its 'mean' is the mean of 1000 bootstrap replicates; the point estimate should be within ~0.001)
worst = 0.0
for grp in W:
    for m in ("model", "model+prior", "freq_prior"):
        for met in ("mrr", "hit@1", "hit@5", "recall@5"):
            p = (W[grp] * pp[m][met]).sum() / W[grp].sum()
            j = rj["results"][f"{grp}/{m}"][met]["mean"]
            worst = max(worst, abs(p - j))
print(f"largest |point estimate - JSON bootstrap mean| over 36 cells: {worst:.5f}")
if worst > 0.002: sys.exit("DOES NOT REPRODUCE the JSON; stop here and tell me")

# 2) peptide bootstrap (as in the JSON, strata separately) versus protein-cluster bootstrap, same weights
bi = np.where(multi)[0]; si = np.where(~multi)[0]
rg = np.random.default_rng(1)
bidx = rg.integers(0, len(bi), size=(B, len(bi))); sidx = rg.integers(0, len(si), size=(B, len(si)))
def pci(x):
    v = w9 * x[bi][bidx].mean(1) + (1 - w9) * x[si][sidx].mean(1)
    return np.percentile(v, 2.5), np.percentile(v, 97.5)
rows = []
for grp in W:
    for m in ("model", "model+prior", "freq_prior", "random"):
        for met in ("hit@1", "hit@5", "recall@5", "mrr"):
            pt, lo, hi = cci(pp[m][met], W[grp]); rows.append((grp, m, met, pt, lo, hi))
    for ref in ("freq_prior", "model+prior"):
        for met in ("hit@1", "mrr"):
            pt, lo, hi = cci(pp["model"][met] - pp[ref][met], W[grp]); rows.append((grp, f"diff_model_minus_{ref}", met, pt, lo, hi))
df = pd.DataFrame(rows, columns=["group", "method", "metric", "point", "lo", "hi"])
df.to_csv("results/table2_cluster_ci.csv", index=False)
for r in df[df.group == "weighted"].itertuples():
    print(f"{r.group:8s} {r.method:28s} {r.metric:9s} {r.point:+.4f} ({r.lo:+.4f} to {r.hi:+.4f})")
print("\nwidth ratio, protein-cluster / peptide bootstrap (weighted):")
for m, met in (("model", "mrr"), ("model+prior", "mrr"), ("freq_prior", "mrr"), ("model", "hit@1"), ("model+prior", "hit@1")):
    pt, lo, hi = cci(pp[m][met], W["weighted"]); a, b = pci(pp[m][met])
    print(f"  {m:12s} {met:6s} cluster {hi-lo:.4f}  peptide {b-a:.4f}  ratio {(hi-lo)/(b-a):.2f}")
