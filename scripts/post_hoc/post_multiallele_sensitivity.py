"""POST HOC. How much do the test results depend on how multi-allele labels were assigned?

MUNIS does not say how alleles were assigned to peptides from multi-allelic samples (manuscript limitations, "Labels and training data"), and
this cannot be recovered from the table. What can be done is to show how the headline numbers behave when the least certain
labels are left out. Groups of test peptides by their known-allele set (known alleles = val + test positives, as everywhere):
  single       : one known allele
  multi, 1 locus: two or more known alleles, all from one gene (HLA-A, -B or -C)
  multi, >1 locus: known alleles from more than one gene (the 'more than one gene' row of Table 6; probably one sample's genotype)
  by set size  : 1, 2, 3, 4 or more known alleles
Analyses: A groups; B headline MRR after leaving out the cross-locus peptides; C single-allele peptides only; D by set size.
Check first: the cross-locus group should hold 1,624 test peptides (Table 6).

  python scripts/post_hoc/post_multiallele_sensitivity.py --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 \
      | tee results/final/post_multiallele_sensitivity.txt
"""
import argparse, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import Test

ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
T = Test(a.tags, a.outdir, a.data, a.seed, a.boot)


def genes(names):
    return {re.match(r"HLA-([A-Z])", x).group(1) for x in names}


nk = np.array([len(k) for k in T.known])
ng = np.array([len(genes(k)) for k in T.known_names])
single = nk == 1
multi_1 = (nk >= 2) & (ng == 1)
multi_x = (nk >= 2) & (ng > 1)
print(f"{T.n} test peptides: single {single.sum()}, multi one locus {multi_1.sum()}, multi cross-locus {multi_x.sum()} "
      f"(Table 6 says 1,624); true multi-allele share {T.W:.3f}")
M, P = T.model["mrr"], T.prior["mrr"]


def row(lab, m, share="true"):
    if m.sum() < 30:
        print(f"{lab:38s} n {int(m.sum()):6d}  too few"); return
    print(f"{lab:38s} n {int(m.sum()):6d}  AlleleRank {T.fmt(M, m, share)}  count prior {T.fmt(P, m, share)}  diff {T.fmt(M - P, m, share, signed=True)}")


print("\nA. groups (plain means inside each group)")
for lab, m in [("single-allele", single), ("multi-allele, one locus", multi_1), ("multi-allele, more than one locus", multi_x)]:
    row(lab, m, "own")
print("\nB. headline weighted MRR (multi-allele share fixed at the test-set value) with and without the cross-locus peptides")
row("all test peptides", np.ones(T.n, bool))
row("without cross-locus peptides", ~multi_x)
print("   (the same, weighting each remaining group to its own share)")
row("without cross-locus peptides, own share", ~multi_x, "own")
print("\nC. single-allele peptides only (no ambiguity about which allele)")
row("single-allele only", single, "own")
print("\nD. by number of known alleles (plain means)")
for lab, m in [("1 known allele", nk == 1), ("2 known alleles", nk == 2), ("3 known alleles", nk == 3), (">= 4 known alleles", nk >= 4)]:
    row(lab, m, "own")
tr = T.d[(T.d.split == "train") & (T.d.label == 1)].groupby("pep").mhc.nunique()
print(f"\ntraining split: {len(tr)} positive HLA peptides, {int((tr > 1).sum())} ({100 * (tr > 1).mean():.1f}%) with more than one allele "
      f"(the manuscript's 86,068 of 351,621 is counted on the whole table, so the numbers differ by design)")
print("\nPOST HOC. This shows sensitivity, not correctness: if multi-allele labels were predicted by the source tools, leaving")
print("them out does not remove that. It shows whether the headline depends on them. Every value is a lower bound.")
