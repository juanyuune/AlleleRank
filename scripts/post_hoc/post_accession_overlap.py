"""POST HOC (13 December 2026). Do the test results depend on test peptides whose source protein shares a base accession with a
training protein?

The split was made on the accession string, so no accession is shared between the splits, but the same protein can appear under
two spellings that differ only in a version or isoform suffix (for example NP_005125.1 and NP_005125.2, or Q96IQ9 and Q96IQ9.2).
Such a pair is at least very similar in sequence, so the test peptide may have a training relative that the split did not exclude.

Definition (fixed before the results were seen):
  base accession = the accession with a trailing '.<digits>' removed, and a trailing '-<digits>' removed only for UniProt-style
                   accessions (isoform suffix). Nothing else is changed.
  training proteins = source proteins of the HLA positive rows of the train split.
  a test peptide is 'overlapping' if its source protein (the most frequent one for that peptide, as in _common.Test) has a base
  accession that is also the base accession of a training protein.
Reported: counts, and weighted MRR (multi-allele share fixed at the test-set value, source-protein cluster bootstrap) for all test
peptides, for the non-overlapping peptides and for the overlapping ones, for AlleleRank (mean of the seeds) and the count prior.

  python scripts/post_hoc/post_accession_overlap.py --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 \
      | tee results/final/post_accession_overlap.txt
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

UNIPROT = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")


def base(x):
    x = str(x)
    x = re.sub(r"\.\d+$", "", x)
    m = re.match(r"^(.*)-\d+$", x)
    if m and UNIPROT.match(m.group(1)):
        x = m.group(1)
    return x


d = T.d
train_prot = set(d[(d.split == "train") & (d.label == 1)].prot.dropna())
test_prot = set(d[(d.split == "test") & (d.label == 1)].prot.dropna())
train_base = {base(x) for x in train_prot}
print(f"train source proteins (HLA positives): {len(train_prot)}; test source proteins: {len(test_prot)}")
print(f"exact accession overlap: {len(train_prot & test_prot)}")
ov_acc = {x for x in test_prot if base(x) in train_base}
print(f"test accessions whose base accession is also a training base accession: {len(ov_acc)} "
      f"({100 * len(ov_acc) / len(test_prot):.1f}% of test accessions)")

ov = np.array([base(p) in train_base for p in T.prot])
print(f"\ntest peptides: {T.n}; overlapping {int(ov.sum())} ({100 * ov.mean():.1f}%); non-overlapping {int((~ov).sum())}")
print(f"source proteins in the non-overlapping subset: {len(set(T.prot[~ov]))}; in the overlapping subset: {len(set(T.prot[ov]))}")
M, P = T.model["mrr"], T.prior["mrr"]


def row(lab, m):
    if m.sum() < 30:
        print(f"{lab:34s} n {int(m.sum()):6d}  too few"); return
    print(f"{lab:34s} n {int(m.sum()):6d}  multi-allele share {T.multi[m].mean():.3f}  "
          f"AlleleRank {T.fmt(M, m)}  count prior {T.fmt(P, m)}  diff {T.fmt(M - P, m, signed=True)}")


print("\nweighted MRR (multi-allele share fixed at the test-set value)")
row("all test peptides", np.ones(T.n, bool))
row("without base-accession overlap", ~ov)
row("with base-accession overlap", ov)
print("\nPOST HOC. The split itself is unchanged. This only shows whether peptides whose source protein has a training namesake")
print("score differently from the rest. It does not remove other homologues (sequence identity was not measured).")
