"""How many saved logit scores sit at the clip bound, B = log((1 - 1e-7) / 1e-7) = 16.118.
Reads results/final/testall_full_noflank_rank_s{0,1,2}.npz and prints, per seed, the share of scores at the upper and
lower bound, clipped alleles per peptide, peptides whose top score is at the bound (a top tie), and the alleles most
often clipped.
"""
import numpy as np
B = np.log((1-1e-7)/1e-7)          # logit clip bound, about 16.118
print("bound", B)
for s in (0, 1, 2):
    z = np.load(f"results/final/testall_full_noflank_rank_s{s}.npz", allow_pickle=False)
    if s == 0: print("keys", list(z.keys()))
    S = z["S"].astype(np.float64)
    hi = S >= B - 1e-3
    lo = S <= -B + 1e-3
    print(f"\nseed {s}: shape {S.shape}")
    print(f"  share at upper bound {hi.mean():.4f}, lower bound {lo.mean():.4f}")
    per_pep = hi.sum(1)
    print("  clipped-high alleles per peptide: mean %.1f, median %d, max %d; peptides with >=1: %.3f"
          % (per_pep.mean(), np.median(per_pep), per_pep.max(), (per_pep > 0).mean()))
    top = S.max(1)
    print(f"  peptides whose top score is at the bound: {(top >= B - 1e-3).mean():.4f}")
    print(f"  peptides with >=2 alleles at the bound (a top tie): {(per_pep >= 2).mean():.4f}")
    cols = hi.mean(0)
    idx = np.argsort(-cols)[:5]
    print("  alleles most often at bound (col index: share):", [(int(i), round(float(cols[i]), 3)) for i in idx])
    print("  alleles never at bound:", int((cols == 0).sum()), "of", S.shape[1])
    print("  distinct values among clipped scores:", np.unique(S[hi]).size)
