"""Supplementary Table S1 (earlier Tables 11 and 12) on the common 2,000 validation peptides with the pair-wise models at the tuned prior weight.
Reuses the loading/tuning logic of tune_pair_prior.py analyze. Ranking rows come from the saved per-peptide MRR
in results/final_list0/rescore_pp (keys mrr, mrr_prior, n_known, pep). Weighted by rule (i). Peptide-level bootstrap.
Usage: python scripts/supplementary/tables11_12_w1.py --tags full_pair_s0 full_pair_s1 full_pair_s2
"""
import argparse, os, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--rank_dir", default="results/final_list0/rescore_pp")
ap.add_argument("--ref_npz", default="results/rankscores_m500_prot.npz")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--share", type=float, default=0.172)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--seeds", nargs="*", default=["s0", "s1", "s2"])
a = ap.parse_args()
GRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]


def mrr_of(S, known):
    order = np.argsort(-S, axis=1, kind="stable")
    rank_of = np.empty_like(order)
    rows = np.arange(S.shape[0])[:, None]
    rank_of[rows, order] = np.arange(S.shape[1])[None, :]
    return 1.0 / (np.array([rank_of[i, k].min() for i, k in enumerate(known)]) + 1)


ref = [str(x) for x in np.load(a.ref_npz, allow_pickle=False)["alleles"]]
aidx = {x: i for i, x in enumerate(ref)}
d = pd.read_csv(a.data, keep_default_na=False, na_values=[""])
d["is_hla"] = d.is_hla.astype(str).eq("True")
d = d[d.is_hla]
prior = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(ref).fillna(0).values
logprior = np.log(prior + 1.0)
ks = d[(d.label == 1) & d.split.isin(["val", "test"])]
ka = ks.groupby("pep").mhc.apply(lambda s: sorted(set(aidx[x] for x in s if x in aidx)))


def load_rank(prefix):
    zs = [np.load(os.path.join(a.rank_dir, f"{prefix}_{s}_n2000.npz"), allow_pickle=False) for s in a.seeds]
    return zs


noflank, flank = load_rank("full_noflank_rank"), load_rank("full_rank")
l0 = [str(x) for x in noflank[0]["pep"]]
for z in noflank + flank:
    if [str(x) for x in z["pep"]] != l0:
        sys.exit("rescore files do not share one peptide list")
nk = np.asarray(noflank[0]["n_known"])
multi = nk >= 2
bi, si = np.where(multi)[0], np.where(~multi)[0]
rng = np.random.default_rng(a.seed)
BI = rng.integers(0, len(bi), size=(a.boot, len(bi)))
SI = rng.integers(0, len(si), size=(a.boot, len(si)))
wm = lambda x: a.share * x[bi].mean() + (1 - a.share) * x[si].mean()


def ci(x):
    v = a.share * x[bi][BI].mean(axis=1) + (1 - a.share) * x[si][SI].mean(axis=1)
    return wm(x), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def fmt(x, signed=False):
    m, lo, hi = ci(x)
    return f"{m:+.4f} ({lo:+.4f} to {hi:+.4f})" if signed else f"{m:.4f} ({lo:.4f}-{hi:.4f})"


mean = lambda zs, k: np.mean([np.asarray(z[k], dtype=float) for z in zs], axis=0)
rows = {"rank_noflank": mean(noflank, "mrr"), "rank_flank": mean(flank, "mrr"),
        "rank_flank_prior(saved)": mean(flank, "mrr_prior")}

pw0, pw5, pwT, ws = [], [], [], []
for t in a.tags:
    z = np.load(os.path.join(a.outdir, f"valscores_{t}.npz"), allow_pickle=False)
    peps = [str(x) for x in z["peptides"]]
    n0 = int(z["n_list0"])
    assert peps[:n0] == l0, f"{t}: common list mismatch"
    assert [str(x) for x in z["alleles"]] == ref, f"{t}: allele order"
    S = z["S"].astype(np.float64)
    known = [ka[p] for p in peps]
    assert (np.array([len(k) for k in known[:n0]]) == nk).all(), f"{t}: known counts differ from saved"
    tune = {w: float(mrr_of(S[n0:] + w * logprior[None, :], known[n0:]).mean()) for w in GRID}
    best = max(GRID, key=lambda w: (tune[w], -w))
    ws.append(best)
    f = lambda w: mrr_of(S[:n0] + w * logprior[None, :], known[:n0])
    pw0.append(f(0.0)); pw5.append(f(0.5)); pwT.append(f(best))
rows["pair_alone"], rows["pair_prior_w0.5"] = np.mean(pw0, 0), np.mean(pw5, 0)
rows["pair_prior_tuned"] = np.mean(pwT, 0)

print("tuned w per seed:", dict(zip(a.tags, ws)))
print("\nTABLE 11 (weighted MRR, common 2,000 validation peptides, mean of seeds)")
for k, v in rows.items():
    print(f"  {k:26s}", fmt(v))
R = rows
print("\nTABLE 12 (paired differences, peptide-level bootstrap)")
pairs = [("rank_flank - pair_prior_tuned", R["rank_flank"] - R["pair_prior_tuned"]),
         ("rank_noflank - pair_prior_tuned", R["rank_noflank"] - R["pair_prior_tuned"]),
         ("rank_flank - pair_prior_w0.5", R["rank_flank"] - R["pair_prior_w0.5"]),
         ("rank_noflank - pair_prior_w0.5", R["rank_noflank"] - R["pair_prior_w0.5"]),
         ("rank_flank - pair_alone", R["rank_flank"] - R["pair_alone"]),
         ("prior added to rank_flank", R["rank_flank_prior(saved)"] - R["rank_flank"]),
         ("flank - noflank", R["rank_flank"] - R["rank_noflank"])]
for k, v in pairs:
    print(f"  {k:34s}", fmt(v, True))
print("\nThe prior weight inside 'rank_flank_prior(saved)' is whatever the rescoring used (check; probably 0.5)."
      " Intervals resample peptides, not source proteins, and exclude variation between seeds.")