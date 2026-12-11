#!/usr/bin/env python3
"""Score the IEDB T-cell table with MHCflurry (CPU; separate environment envs/mhcf; no flanks).

Same peptides, 156 candidate alleles, known alleles and subsets as scripts/tcell_nn_baseline.py / score_tcell.py:
'all' = every peptide of derived/tcell_test_pairs.csv (known alleles = all its pairs), 'strict' = peptides with at
least one strict pair (known alleles = its strict pairs).  Alleles are ranked per peptide by

  PRIMARY    mhcflurry_presentation_percentile  (lower = better; fixed before any T-cell result was seen)
  SENSITIVITY mhcflurry_presentation_score      (higher = better)

Ties are broken by allele order (sorted training names), as for our own models; the share of peptides whose
best known allele is tied with another allele is printed.  No flanking sequence is supplied.
Metrics per peptide: reciprocal rank of the best-ranked known allele (MRR), top-1, top-5, top-10.

Run ONCE for the report.  --limit N is a timing smoke test: it prints timings only, writes smoke_* files, no metrics.
Usage:
  python3.11 scripts/tcell_mhcflurry.py --limit 500            # timing smoke test
  nohup python3.11 scripts/tcell_mhcflurry.py --ours full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 \
        > results/tcell/tcell_mhcflurry.txt 2>&1 &
"""
import argparse, os, re, subprocess, sys, tempfile, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--pairs", default="derived/tcell_test_pairs.csv")
ap.add_argument("--dir", default="results/tcell")
ap.add_argument("--exe", default="envs/mhcf/bin/mhcflurry-predict")
ap.add_argument("--ours", nargs="*", default=[])
ap.add_argument("--chunk", type=int, default=500, help="peptides per call (x156 rows)")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
METRICS = ["mrr", "top1", "top5", "top10"]
PCT, SCORE = "mhcflurry_presentation_percentile", "mhcflurry_presentation_score"

d = pd.read_csv(a.data, usecols=["mhc", "is_hla"], keep_default_na=False)
train_names = sorted(set(d[d.is_hla.astype(str).str.lower().isin(["true", "1"])].mhc))
assert len(train_names) == 156, len(train_names)
flat = [re.sub(r"[:*]", "", x) for x in train_names]          # HLA-A01:01 -> HLA-A0101 (accepted by MHCflurry)
assert len(set(flat)) == 156
col = {x: j for j, x in enumerate(flat)}

pairs = pd.read_csv(a.pairs, keep_default_na=False)
pairs["strict_b"] = pairs.strict.astype(str).str.lower().isin(["true", "1"])
pairs["a"] = pairs.allele.map(lambda x: re.sub(r"[:*]", "", str(x)))
bad = sorted(set(pairs.a) - set(col))
assert not bad, f"alleles outside the 156: {bad[:5]}"
peps_all = sorted(set(pairs.pep))
if a.limit:
    peps_all = peps_all[:a.limit]
assert all(8 <= len(p) <= 15 for p in peps_all)
print(f"peptides to score: {len(peps_all)} x 156 alleles = {len(peps_all) * 156} rows", flush=True)

n = len(peps_all)
PC = np.full((n, 156), np.nan, dtype=np.float32)
SC = np.full((n, 156), np.nan, dtype=np.float32)
t0 = time.time()
for s in range(0, n, a.chunk):
    ps = peps_all[s:s + a.chunk]
    inp = pd.DataFrame({"allele": np.tile(flat, len(ps)), "peptide": np.repeat(ps, 156)})
    with tempfile.TemporaryDirectory() as td:
        fi, fo = os.path.join(td, "in.csv"), os.path.join(td, "out.csv")
        inp.to_csv(fi, index=False)
        r = subprocess.run([a.exe, fi, "--out", fo], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:]); sys.exit("mhcflurry-predict failed")
        out = pd.read_csv(fo)
    assert len(out) == len(inp), "row count changed"
    assert PCT in out and SCORE in out, list(out.columns)
    pi = pd.Series(np.arange(s, s + len(ps)), index=ps)
    ri = out.peptide.map(pi).values.astype(int)
    ci = out.allele.map(col).values.astype(int)
    PC[ri, ci] = out[PCT].values
    SC[ri, ci] = out[SCORE].values
    print(f"  scored {min(s + a.chunk, n)}/{n} peptides, {(time.time() - t0) / 60:.1f} min", flush=True)
assert not np.isnan(PC).any() and not np.isnan(SC).any(), "missing predictions"
os.makedirs(a.dir, exist_ok=True)
pre = "smoke_" if a.limit else ""
np.savez(os.path.join(a.dir, pre + "tcell_mhcflurry_scores.npz"), pep=np.array(peps_all), alleles=np.array(flat), pct=PC, score=SC)
if a.limit:
    print(f"smoke test only: {n} peptides in {(time.time() - t0) / 60:.2f} min; full table = {11523 / n * (time.time() - t0) / 60:.0f} min (extrapolated). No metrics printed; do NOT report.")
    sys.exit(0)


def per_pep(S, known, lower_better):
    """S: peptides x 156; known: list of index lists; stable ties by allele index."""
    key = S if lower_better else -S
    order = np.argsort(key, axis=1, kind="stable")
    rank = np.empty_like(order)
    rows = np.arange(S.shape[0])[:, None]
    rank[rows, order] = np.arange(S.shape[1])[None, :]
    best = np.array([rank[i, k].min() for i, k in enumerate(known)])
    # tie share: best known allele has the same value as another allele
    tied = np.array([(key[i] == key[i, k[np.argmin(rank[i, k])]]).sum() > 1 for i, k in enumerate(known)])
    return {"mrr": 1.0 / (best + 1), "top1": (best < 1).astype(float), "top5": (best < 5).astype(float),
            "top10": (best < 10).astype(float)}, tied.mean()


rng = np.random.default_rng(a.seed)
pidx = {p: i for i, p in enumerate(peps_all)}
out_npz = {}
for subset in ["all", "strict"]:
    sub = pairs if subset == "all" else pairs[pairs.strict_b]
    known = sub.groupby("pep").a.apply(lambda s: sorted(set(s))).to_dict()
    peps = sorted(known)
    rows = [pidx[p] for p in peps]
    kk = [np.array([col[m] for m in known[p]]) for p in peps]
    out_npz[f"{subset}/pep"] = np.array(peps)
    nb = len(peps)
    idx = rng.integers(0, nb, size=(a.boot, nb))
    ours = {}
    for k in METRICS:
        zs = []
        for t in a.ours:
            z = np.load(f"{a.dir}/tcell_{t}_pp.npz", allow_pickle=True)
            zp = list(z[f"{subset}/pep"]); o = {p: i for i, p in enumerate(zp)}
            assert set(zp) == set(peps)
            zs.append(z[f"{subset}/model/{k}"][[o[p] for p in peps]])
        if zs:
            ours[k] = np.stack(zs).mean(0)
    print(f"\n=== subset: {subset} (n = {nb} peptides) ===")
    for name, S, lower in [("mhcflurry_pct", PC[rows], True), ("mhcflurry_score", SC[rows], False)]:
        res, tie = per_pep(S, kk, lower)
        tag = "PRIMARY (presentation percentile)" if name == "mhcflurry_pct" else "sensitivity (presentation score)"
        print(f"  {tag}; share of peptides whose best known allele is tied with another allele: {tie:.4f}")
        for k in METRICS:
            v = res[k]
            out_npz[f"{subset}/{name}/{k}"] = v
            bs = v[idx].mean(1)
            line = f"    {name:<16} {k:<6} {v.mean():.4f} [{np.percentile(bs, 2.5):.4f},{np.percentile(bs, 97.5):.4f}]"
            if ours:
                dd = ours[k] - v
                bd = dd[idx].mean(1)
                line += f"   | final model - tool: {dd.mean():+.4f} [{np.percentile(bd, 2.5):+.4f},{np.percentile(bd, 97.5):+.4f}]"
            print(line)
np.savez(os.path.join(a.dir, "tcell_mhcflurry_pp.npz"), **out_npz)
print("\nwrote", os.path.join(a.dir, "tcell_mhcflurry_pp.npz"), "and tcell_mhcflurry_scores.npz")
print("Intervals resample peptides (no antigen accession); paired differences use the mean of the given seeds.")
print("MHCflurry training data may overlap T-cell peptides that were removed only against MUNIS (not checkable here).")