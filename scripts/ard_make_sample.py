"""Fixed random sample of 3,000 test peptides (8-11 aa) for the ARDisplay-I comparison.
Rules: docs/ard_comparison_rules.md."""
import numpy as np, pandas as pd
SEED = 20261209   # arbitrary; fixed before any ARDisplay-I score exists
z = np.load("results/final/testall_full_noflank_rank_s0.npz", allow_pickle=False)
peps = np.array([str(x) for x in z["peptides"]])
L = np.array([len(p) for p in peps])
ok = np.where((L >= 8) & (L <= 11))[0]
print("test peptides", len(peps), "| 8-11 aa", len(ok), "| other lengths", len(peps) - len(ok))
rng = np.random.default_rng(SEED)
idx = np.sort(rng.choice(ok, size=3000, replace=False))
nk = z["n_known"][idx]
pd.DataFrame({"idx": idx, "pep": peps[idx], "len": L[idx], "n_known": nk}).to_csv("results/ard_sample.csv", index=False)
print("sample", len(idx), "| share with >=2 known alleles %.3f (all test %.3f)" % ((nk >= 2).mean(), (z["n_known"] >= 2).mean()))
print("lengths in sample:", {int(a): int(b) for a, b in zip(*np.unique(L[idx], return_counts=True))})
ref = np.load("results/rankscores_m500_prot.npz", allow_pickle=False)
rp = [str(x) for x in ref["peptides"]]
print("Table 9 sample: n=%d, lengths %d-%d, overlap with this sample %d"
      % (len(rp), min(map(len, rp)), max(map(len, rp)), len(set(rp) & set(peps[idx]))))
