"""Weighted ranking metrics (multi-allele share W) with paired bootstrap, for Supplementary Tables S2 and S4 of the manuscript.
The labels and the file name cv_weighted_S3.csv come from an earlier numbering: 'S3' here is Supplementary Table S2
(pair-wise vs ranking loss, five folds); 'S4' is Supplementary Table S4 (backbones, folds 0 and 1).
Reads results/*/rescore_pp_whole/*_n2000.npz (written by rank_eval_whole.py). Does not change any input file.
Usage: python -I scripts/cv_weighted_full.py results"""
import glob, os, re, sys
import numpy as np, pandas as pd

W, NBOOT, SEED, REF, PAIR = 0.172, 2000, 1, "l_rank", "s4_h500"
root = sys.argv[1] if len(sys.argv) > 1 else "results"
MET = ["mrr", "top1", "top5"]
COLS = [m + s for m in MET for s in ("", "_prior")]

pp = {}
for p in sorted(glob.glob(os.path.join(root, "*", "rescore_pp_whole", "*_n2000.npz"))):
    tag = os.path.basename(p)[:-len("_n2000.npz")]
    m = re.match(r"(.+)_f(\d+)$", tag)
    if not m:
        continue
    d = np.load(p, allow_pickle=False)
    df = pd.DataFrame({"pep": d["pep"].astype(str), "multi": np.asarray(d["n_known"]) > 1})
    for c in COLS:
        df[c] = np.asarray(d[c], dtype=float)
    pp[(m.group(1), int(m.group(2)))] = df
print("files:", len(pp))
rng = np.random.default_rng(SEED)


def merged(cfgs, folds):
    """per fold: one frame with the columns of every config (suffix __cfg), on the common peptides"""
    out = []
    for f in folds:
        base = None
        for c in cfgs:
            d = pp[(c, f)].rename(columns={k: k + "__" + c for k in COLS}).rename(columns={"multi": "multi__" + c})
            base = d if base is None else base.merge(d, on="pep")
        mc = ["multi__" + c for c in cfgs]
        keep = base[mc].nunique(axis=1) == 1  # same multi flag in every config
        base = base[keep].copy()
        base["multi"] = base[mc[0]]
        out.append(base)
    return out


def wfold(frame, col, idx_s=None, idx_m=None):
    s = frame.loc[~frame.multi, col].values
    m = frame.loc[frame.multi, col].values
    if idx_s is not None:
        s, m = s[idx_s], m[idx_m]
    return (1 - W) * s.mean() + W * m.mean()


def stat(frames, a, b=None, boot=None):
    vals = []
    for i, fr in enumerate(frames):
        i_s, i_m = (None, None) if boot is None else boot[i]
        x = wfold(fr, a, i_s, i_m)
        if b is not None:
            x -= wfold(fr, b, i_s, i_m)
        vals.append(x)
    return float(np.mean(vals)), vals


def draws(frames):
    ns = [(int((~fr.multi).sum()), int(fr.multi.sum())) for fr in frames]
    return [[(rng.integers(0, s, s), rng.integers(0, m, m)) for s, m in ns] for _ in range(NBOOT)]


def ci(frames, a, b, B):
    bs = np.array([stat(frames, a, b, bt)[0] for bt in B])
    return np.percentile(bs, [2.5, 97.5])


def fmt(x, lo, hi):
    return f"{x:+.3f} ({lo:+.3f} to {hi:+.3f})" if lo is not None else f"{x:.3f}"


# ---------- S3: pair-wise (s4_h500) vs ranking (l_rank), all five folds
f5 = sorted(f for c, f in pp if c == PAIR and (REF, f) in pp)
fr5 = merged([REF, PAIR], f5)
B5 = draws(fr5)
R, P = "__" + REF, "__" + PAIR
models = [("Pair-wise loss", "{m}" + P), ("Pair-wise loss + prior (w 0.5, untuned)", "{m}_prior" + P),
          ("Ranking loss", "{m}" + R), ("Ranking loss + prior (w 0.5, untuned)", "{m}_prior" + R)]
diffs = [("Ranking loss minus pair-wise loss", "{m}" + R, "{m}" + P),
         ("Both with prior", "{m}_prior" + R, "{m}_prior" + P),
         ("Ranking loss alone minus pair-wise loss + prior", "{m}" + R, "{m}_prior" + P)]
rows = []
print(f"\nS3 folds {f5}, peptides per fold {[len(f) for f in fr5]}, W={W}, NBOOT={NBOOT}")
for name, pat in models:
    r = {"row": name}
    for m in MET:
        c = pat.format(m=m)
        x, _ = stat(fr5, c)
        lo, hi = ci(fr5, c, None, B5) if m == "mrr" else (None, None)
        r[m] = fmt(x, lo, hi) if m == "mrr" else f"{x:.3f}"
    rows.append(r)
for name, pa, pb in diffs:
    r = {"row": "Paired difference: " + name}
    for m in MET:
        x, v = stat(fr5, pa.format(m=m), pb.format(m=m))
        lo, hi = ci(fr5, pa.format(m=m), pb.format(m=m), B5)
        r[m] = fmt(x, lo, hi)
        if m == "mrr":
            print(f"  per-fold diff, {name}:", [round(float(t), 3) for t in v])
    rows.append(r)
s3 = pd.DataFrame(rows)
print(s3.to_string(index=False))
s3.to_csv(os.path.join(root, "cv_weighted_S3.csv"), index=False)

# ---------- S4: backbones on folds 0 and 1, reference = fine-tuned 8M ranking loss
cfgs = sorted({c for c, _ in pp})
rows = []
print("\nS4 folds 0,1 (ranking loss reference l_rank; pair-wise row = s4_h500)")
order = [("ESM2 8M (starting model), pair-wise", PAIR), ("ESM2 8M fine-tuned, ranking", REF), ("ESM2 8M, plain head (no MCNN)", "nomcnn_rank"), ("ESM2 8M random init", "r8_rank_esmrand"),
         ("ESM2 35M fine-tuned", "e35_rank"), ("ESM2 8M frozen", "fz8_rank"), ("ESM2 35M frozen", "fz35_rank"), ("Ankh Base frozen", "fzank_rank")]
for name, c in order:
    fo = [f for f in (0, 1) if (c, f) in pp and (REF, f) in pp]
    if len(fo) < 2:
        print("  missing folds for", c, fo)
        continue
    fr = merged([REF] + ([c] if c != REF else []), fo)
    sfx = "__" + c if c != REF else "__" + REF
    x1, v1 = stat(fr, "mrr" + sfx)
    x2, v2 = stat(fr, "mrr_prior" + sfx)
    r = {"backbone": name, "MRR": round(x1, 4), "MRR_fold0": round(v1[0], 4), "MRR_fold1": round(v1[1], 4), "MRR_prior_w0.5": round(x2, 4)}
    if c != REF:
        B = draws(fr)
        x, v = stat(fr, "mrr" + sfx, "mrr__" + REF)
        lo, hi = ci(fr, "mrr" + sfx, "mrr__" + REF, B)
        r.update({"diff_vs_8M_ft": fmt(x, lo, hi), "diff_fold0": round(v[0], 4), "diff_fold1": round(v[1], 4)})
    rows.append(r)
s4 = pd.DataFrame(rows)
print(s4.to_string(index=False))
s4.to_csv(os.path.join(root, "cv_weighted_S4.csv"), index=False)