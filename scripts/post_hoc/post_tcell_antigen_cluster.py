"""POST HOC. T-cell results with intervals that resample ANTIGENS instead of peptides.

The T-cell intervals in the manuscript resample peptides because the table kept no antigen identifier, so peptides from
one antigen are treated as independent and the intervals are probably too narrow. The raw IEDB export (data/tcell_full_v3.csv,
161 columns, two header rows) may hold the epitope's parent protein or source organism. This script has two steps.

  Step 1  list candidate columns (names are not assumed; read them yourself):
      python scripts/post_hoc/post_tcell_antigen_cluster.py --list_cols
  Step 2  choose one or more column POSITIONS (0-based, as printed) and run:
      python scripts/post_hoc/post_tcell_antigen_cluster.py --cluster_cols 17 --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2
  A peptide's cluster = the most frequent non-empty value of the chosen column among the export rows with that peptide.
  Peptides without a value get a cluster of their own (their share is printed; many of them make the interval too narrow again).
  Try a fine column (parent protein) and a coarse one (source organism); report which one you used and why.
Needs results/tcell/tcell_<tag>_pp.npz (keys '<subset>/pep', '<subset>/model/mrr', '<subset>/prior/mrr', as written by score_tcell.py).
"""
import argparse, os, sys
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--tcell", default="data/tcell_full_v3.csv")
ap.add_argument("--list_cols", action="store_true")
ap.add_argument("--cluster_cols", nargs="+", type=int, default=[])
ap.add_argument("--tags", nargs="*", default=[])
ap.add_argument("--dir", default="results/tcell")
ap.add_argument("--pep_col", type=int, default=11, help="position of the peptide column (build_tcell_test.py uses 11)")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
KEYS = ["parent", "source", "organism", "antigen", "molecule", "protein", "accession", "gene", "taxon"]

if a.list_cols:
    h = pd.read_csv(a.tcell, header=None, nrows=2, dtype=str, low_memory=False).fillna("")
    for j in range(h.shape[1]):
        name = f"{h.iloc[0, j]} | {h.iloc[1, j]}"
        flag = "  <-- candidate" if any(k in name.lower() for k in KEYS) else ""
        if flag or j in (a.pep_col,):
            print(f"{j:4d}  {name}{flag}")
    print("\n(only candidate columns and the peptide column are listed; print everything with --tcell and head -2 if needed)")
    sys.exit(0)

if not a.cluster_cols or not a.tags:
    sys.exit("give --cluster_cols and --tags (or use --list_cols first)")
rng = np.random.default_rng(a.seed)
z0 = np.load(f"{a.dir}/tcell_{a.tags[0]}_pp.npz", allow_pickle=True)
pep_all = [str(x) for x in z0["all/pep"]]
want = set(pep_all)
cols = [a.pep_col] + a.cluster_cols
cnt = {j: {} for j in a.cluster_cols}
for ch in pd.read_csv(a.tcell, header=None, skiprows=2, usecols=cols, chunksize=200000, dtype=str, low_memory=False):
    ch = ch[ch[a.pep_col].isin(want)]
    for j in a.cluster_cols:
        for p, v in zip(ch[a.pep_col], ch[j].fillna("").str.strip()):
            if v:
                cnt[j].setdefault(p, {}).setdefault(v, 0)
                cnt[j][p][v] += 1


def boot_ci(x, cid):
    G = int(cid.max()) + 1
    s = np.bincount(cid, weights=x, minlength=G)
    c = np.bincount(cid, minlength=G).astype(float)
    idx = rng.integers(0, G, size=(a.boot, G))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


for subset in ["all", "strict"]:
    pep = [str(x) for x in z0[f"{subset}/pep"]]
    for t in a.tags[1:]:
        zt = np.load(f"{a.dir}/tcell_{t}_pp.npz", allow_pickle=True)
        assert [str(x) for x in zt[f"{subset}/pep"]] == pep, "peptide order differs between seeds"
    zs = [np.load(f"{a.dir}/tcell_{t}_pp.npz", allow_pickle=True) for t in a.tags]
    mrr = np.mean([z[f"{subset}/model/mrr"] for z in zs], axis=0)
    prior = np.mean([z[f"{subset}/prior/mrr"] for z in zs], axis=0)
    print(f"\n=== subset {subset}: {len(pep)} peptides ===")
    idx = rng.integers(0, len(pep), size=(a.boot, len(pep)))
    for name, v in [("AlleleRank", mrr), ("count prior", prior), ("AlleleRank - count prior", mrr - prior)]:
        bs = v[idx].mean(1)
        print(f"  {name:26s} resampling peptides  {v.mean():+.3f} ({np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f})")
    for j in a.cluster_cols:
        lab = [max(cnt[j][p], key=cnt[j][p].get) if p in cnt[j] else None for p in pep]
        miss = sum(l is None for l in lab)
        lab = [l if l is not None else f"__single_{i}" for i, l in enumerate(lab)]
        cid = pd.factorize(pd.Series(lab))[0]
        sizes = np.bincount(cid)
        print(f"  column {j}: {cid.max() + 1} clusters; peptides without a value (own cluster) {miss} ({100 * miss / len(pep):.1f}%); "
              f"largest cluster {sizes.max()} peptides ({100 * sizes.max() / len(pep):.1f}%)")
        for name, v in [("AlleleRank", mrr), ("count prior", prior), ("AlleleRank - count prior", mrr - prior)]:
            m, lo, hi = boot_ci(v, cid)
            print(f"  {name:26s} resampling column {j}: {m:+.3f} ({lo:+.3f} to {hi:+.3f})")
print("\nPOST HOC. Intervals omit seed variance. If one antigen dominates the set, the clustered interval will be wide: say so.")
