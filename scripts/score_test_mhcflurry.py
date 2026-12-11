#!/usr/bin/env python3
"""Score the MUNIS TEST-split peptides with MHCflurry (CPU, envs/mhcf, no flanks) for the supertype metric.

Uses exactly the peptides and allele order stored in a final-model test file (testall_*.npz), so the output
aligns with it row for row. Same call as scripts/tcell_mhcflurry.py (mhcflurry-predict, flat allele names).
Saved: peptides, alleles (as in the model file), pct, score, S = -pct (higher = better, so that
scripts/supertype_mrr.py can read it like a model file). Ties: stable by allele index.
This is a post-hoc run (after the model's test results were known); label it so in the manuscript.

  python3.11 scripts/score_test_mhcflurry.py --limit 500          # timing smoke test, writes smoke_*
  nohup python3.11 scripts/score_test_mhcflurry.py > results/final/test_mhcflurry.txt 2>&1 &
"""
import argparse, os, re, subprocess, sys, tempfile, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="results/final/testall_full_noflank_rank_s0.npz")
ap.add_argument("--out", default="results/final/testall_mhcflurry.npz")
ap.add_argument("--exe", default="envs/mhcf/bin/mhcflurry-predict")
ap.add_argument("--chunk", type=int, default=500)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
PCT, SCORE = "mhcflurry_presentation_percentile", "mhcflurry_presentation_score"

z = np.load(a.ref, allow_pickle=True)
alleles = [str(x) for x in z["alleles"]]
peps = [str(x) for x in z["peptides"]]
assert len(alleles) == 156
flat = [re.sub(r"[:*]", "", x) for x in alleles]
assert len(set(flat)) == 156
col = {x: j for j, x in enumerate(flat)}
if a.limit:
    peps = peps[:a.limit]
assert all(8 <= len(p) <= 15 for p in peps), "peptide length outside 8-15"
n = len(peps)
print(f"peptides: {n} x 156 alleles = {n * 156} rows", flush=True)
PC = np.full((n, 156), np.nan, dtype=np.float32)
SC = np.full((n, 156), np.nan, dtype=np.float32)
t0 = time.time()
for s in range(0, n, a.chunk):
    ps = peps[s:s + a.chunk]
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
    # peptides may repeat across chunks only if the reference file repeats them; index by position inside the chunk
    pos = {}
    for i, p in enumerate(ps):
        pos.setdefault(p, i)
    ri = s + out.peptide.map(pos).values.astype(int)
    ci = out.allele.map(col).values.astype(int)
    PC[ri, ci] = out[PCT].values
    SC[ri, ci] = out[SCORE].values
    print(f"  scored {min(s + a.chunk, n)}/{n} peptides, {(time.time() - t0) / 60:.1f} min", flush=True)
assert not np.isnan(PC).any() and not np.isnan(SC).any(), "missing predictions"
if a.limit:
    out_path = os.path.join(os.path.dirname(a.out), "smoke_" + os.path.basename(a.out))
    print(f"smoke test: {n} peptides in {(time.time() - t0) / 60:.2f} min; full = {len(z['peptides']) / n * (time.time() - t0) / 60:.0f} min (extrapolated)")
else:
    out_path = a.out
np.savez(out_path, peptides=np.array(peps), alleles=np.array(alleles), pct=PC, score=SC, S=-PC)
print("wrote", out_path)