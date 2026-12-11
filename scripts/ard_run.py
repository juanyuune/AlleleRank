"""Score the fixed 3,000-peptide sample with ARDisplay-I, in checkpointed shards of 50 peptides.
  python -I scripts/ard_run.py --part i --of n    (worker i of n)
  python -I scripts/ard_run.py --merge            (after all shards exist)"""
import os, sys, time, argparse
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--of", type=int, default=1)
ap.add_argument("--shard", type=int, default=50)
ap.add_argument("--merge", action="store_true")
ap.add_argument("--model", default="~/tools/ardisplay-i", help="local copy of ARDisplay-I (see README); its bundled code is executed")
a = ap.parse_args()
smp = pd.read_csv("results/ard_sample.csv"); peps = list(smp.pep)
al = [str(x).replace("HLA-", "") for x in np.load("results/final/testall_full_noflank_rank_s0.npz")["alleles"]]
SH = "results/ard_shards"; os.makedirs(SH, exist_ok=True)
nsh = -(-len(peps) // a.shard)
if a.merge:
    parts = []
    for k in range(nsh):
        f = f"{SH}/shard_{k:04d}.npy"
        assert os.path.exists(f), "missing " + f
        parts.append(np.load(f))
    S = np.concatenate(parts)
    assert S.shape == (len(peps), len(al)), S.shape
    assert not np.isnan(S).any()
    np.save("results/ard_scores.npy", S)
    print("merged", S.shape, "| exact 0.0 share %.3f" % (S == 0).mean())
    sys.exit(0)
from transformers import pipeline
pipe = pipeline(model=os.path.expanduser(a.model), trust_remote_code=True)
for k in range(a.part, nsh, a.of):
    f = f"{SH}/shard_{k:04d}.npy"
    if os.path.exists(f):
        continue
    t = time.time(); rows = []
    for p in peps[k * a.shard:(k + 1) * a.shard]:
        r = pipe([f"{x},{p}" for x in al])
        rows.append([x["Presentation score"] for x in r])
    S = np.array(rows, dtype=np.float64)
    assert S.shape == (len(rows), len(al)), S.shape
    np.save(f + ".tmp.npy", S); os.replace(f + ".tmp.npy", f)
    print(f"part {a.part} shard {k} done in {time.time() - t:.0f} s", flush=True)
