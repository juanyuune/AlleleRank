"""ARDisplay-I vs AlleleRank on the fixed sample. Rules: docs/ard_comparison_rules.md."""
import json, math
import numpy as np, pandas as pd

TAGS = ["full_noflank_rank_s0", "full_noflank_rank_s1", "full_noflank_rank_s2"]
BOOT, SEED = 2000, 0
smp = pd.read_csv("results/ard_sample.csv")
A = np.load("results/ard_scores.npy").astype(np.float64)
assert A.shape == (len(smp), 156), A.shape
assert not np.isnan(A).any()
Z = [np.load(f"results/final/testall_{t}.npz", allow_pickle=False) for t in TAGS]
alleles = [str(x) for x in Z[0]["alleles"]]
peps_all = [str(x) for x in Z[0]["peptides"]]
for z in Z:
    assert [str(x) for x in z["alleles"]] == alleles and [str(x) for x in z["peptides"]] == peps_all
idx = smp.idx.values
assert [peps_all[i] for i in idx] == list(smp.pep)

# known alleles and source proteins exactly as in rank_test_all.py
d = pd.read_csv("derived/el_train_dedup_split.csv", keep_default_na=False, na_values=[""])
d["is_hla"] = d.is_hla.astype(str).eq("True"); d = d[d.is_hla]
aidx = {x: i for i, x in enumerate(alleles)}
ks = d[(d.label == 1) & d.split.isin(["val", "test"])]
ka = ks.groupby("pep").mhc.apply(lambda s: sorted(set(aidx[x] for x in s if x in aidx)))
known = [ka[p] for p in smp.pep]
assert all(len(k) == n for k, n in zip(known, smp.n_known)), "known-allele sets differ from the stored n_known"
tp = d[(d.split == "test") & (d.label == 1)].groupby("pep").prot.agg(lambda s: s.value_counts().index[0])
cid = pd.factorize(smp.pep.map(tp))[0]
assert (cid >= 0).all(), "peptide without source protein"
G = int(cid.max()) + 1


def rr_rules(s, k):
    """Reciprocal rank of the best-ranked known allele: (expected, optimistic, pessimistic, tie-group size)."""
    t = s[k].max()
    gt = int((s > t).sum()); eq = int((s == t).sum()); m = int((s[k] == t).sum())
    tot = math.comb(eq, m)
    exp = sum(math.comb(eq - j, m - 1) / tot / (gt + j) for j in range(1, eq - m + 2))
    return exp, 1.0 / (gt + 1), 1.0 / (gt + eq - m + 1), eq


def table(S):
    return np.array([rr_rules(S[i], known[i]) for i in range(len(known))])


W = float(json.load(open("results/rank_m500_prot.json"))["multi_share_in_split"])
print("W from rank_m500_prot.json %.5f | share in all test peptides %.5f" % (W, (Z[0]["n_known"] >= 2).mean()))
multi = np.array([len(k) >= 2 for k in known])
wt = np.where(multi, W / multi.sum(), (1 - W) / (~multi).sum())
CIDX = np.random.default_rng(SEED).integers(0, G, size=(BOOT, G))


def ci(x):
    sv = np.bincount(cid, weights=wt * x, minlength=G); sw = np.bincount(cid, weights=wt, minlength=G)
    bs = sv[CIDX].sum(axis=1) / sw[CIDX].sum(axis=1)
    return float((wt * x).sum() / wt.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def f(x):
    m, lo, hi = ci(x); return f"{m:.3f} ({lo:.3f}-{hi:.3f})"


print(f"{len(smp)} peptides ({int(multi.sum())} multi, {int((~multi).sum())} single); {G} source proteins; "
      f"95% intervals resample source proteins ({BOOT}), no seed variance")
ar = []
for t, z in zip(TAGS, Z):
    r = table(z["S"][idx].astype(np.float64)); ar.append(r)
    dif = np.abs(r[:, 0] - z["mrr"][idx])
    print(f"{t}: weighted MRR (expected-rank rule) {(wt * r[:, 0]).sum():.4f} | stored-mrr check: max diff {dif.max():.3g}, "
          f"peptides differing >1e-9: {int((dif > 1e-9).sum())}, mean tie-group size {r[:, 3].mean():.2f}")
ours = np.mean([r[:, 0] for r in ar], axis=0)
ard = table(A)
RULES = [("expected", 0), ("optimistic", 1), ("pessimistic", 2)]
print(f"\nAlleleRank (mean of 3 seeds, expected rule): {f(ours)}")
for name, c in RULES:
    print(f"ARDisplay-I ({name} ties): {f(ard[:, c])}")
print("\nMRR by stratum   multi / single")
print(f"   AlleleRank  {ours[multi].mean():.3f} / {ours[~multi].mean():.3f}")
for name, c in RULES:
    print(f"   ARD {name:11s} {ard[multi, c].mean():.3f} / {ard[~multi, c].mean():.3f}")
print("\npaired differences in weighted MRR (AlleleRank - ARDisplay-I; same peptides; protein bootstrap)")
for name, c in RULES:
    m, lo, hi = ci(ours - ard[:, c]); print(f"   vs ARD {name:11s} {m:+.4f} ({lo:+.4f} to {hi:+.4f})")
zero = np.mean([A[i][known[i]].max() == 0.0 for i in range(len(known))])
print(f"\nties in ARDisplay-I: best known allele scored exactly 0.0 for {zero:.3f} of peptides; "
      f"mean tie-group size {ard[:, 3].mean():.1f}")
print("Ground truth is incomplete, so every value is a lower bound.")
