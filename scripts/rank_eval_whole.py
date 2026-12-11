"""Re-score finished runs with a larger allele-ranking check, using the saved weights.

What is different from the ranking check inside train_mcnn.py (which the architecture search used):
  * only the HLA alleles are ranked (names starting with "HLA"; the 13 mouse, bovine, dog and macaque alleles are left out),
    and only peptides with at least one known HLA allele are scored, as in the benchmark of Table 2;
  * more peptides (default 2000 instead of 500);
  * top-1, top-5, recall@5 and MRR, each for the model alone and for model + prior;
  * the per-peptide values are saved, so confidence intervals and paired differences can be bootstrapped over peptides.

train_mcnn.py is NOT modified: the file is read and executed up to the ranking-loss marker, so the data split, the fold, the model
and the saved weights are exactly those of the original run. Every setting of a run is read from its row in results_mcnn_all.csv,
so you only give the tag.

  python scripts/rank_eval_whole.py --outdir results/search --configs s4_h500 --rank_n 2000          # all folds of a config
  python scripts/rank_eval_whole.py --outdir results/loss --configs l_rank --rank_n 2000
  python scripts/rank_eval_whole.py --outdir results/search --tags s1_w2_f0                          # one run
  python scripts/rank_eval_whole.py --outdir results/search --summary [--ref s4_h500]                # fold means +/- SD
  python scripts/rank_eval_whole.py --outdir results/search --pooled [--ref s4_h500] [--rank_n 2000] # bootstrap CIs over peptides

Results: <outdir>/rescore_rank.csv (one row per run) and <outdir>/rescore_pp/<tag>_n<rank_n>.npz (per-peptide values).
Finished (tag, rank_n) pairs are skipped. Do not run this while a training job is using the GPU.
"""
import argparse, glob, os, re, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="results/search")
ap.add_argument("--tags", nargs="*", default=[], help="run tags, e.g. s1_w2_f0")
ap.add_argument("--configs", nargs="*", default=[], help="config names without the fold suffix, e.g. s1_w2 (all folds)")
ap.add_argument("--rank_n", type=int, default=2000, help="peptides in the ranking check (the search used 500)")
ap.add_argument("--prior_w", type=float, default=0.5)
ap.add_argument("--one", default="", help="internal: score one tag in this process")
ap.add_argument("--summary", action="store_true", help="table of fold means and SD over configs")
ap.add_argument("--pooled", action="store_true", help="bootstrap CIs over peptides, pooled over folds")
ap.add_argument("--ref", default="", help="with --summary/--pooled: config used as the reference for paired differences")
ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for --pooled")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train_mcnn.py")
MAIN_CSV = os.path.join(a.outdir, "results_mcnn_all.csv")
OUT_CSV = os.path.join(a.outdir, "rescore_rank_whole.csv")
PP_DIR = os.path.join(a.outdir, "rescore_pp_whole")
METRICS = ["mrr", "top1", "top5", "recall5"]
COLS = (["tag", "config", "fold", "rank_n", "rank_peptides", "n_alleles"] + METRICS + [m + "_prior" for m in METRICS]
        + ["prior_w", "multi_share", "n_known_mean", "minutes"])


def cfg_of(tag):
    return re.sub(r"_f\d+$", "", tag)


def done_pairs():
    import pandas as pd
    if not os.path.exists(OUT_CSV):
        return set()
    d = pd.read_csv(OUT_CSV, dtype=str)
    return set(zip(d.tag, d.rank_n))


# Code that runs inside the namespace of train_mcnn.py (it needs net, predict, tr, va, te, args, dev).
HELPER = r'''
import time as _t
net.load_state_dict(torch.load(os.path.join(args.outdir, "model_" + args.tag + ".pt"), map_location=dev))


def _is_hla(x):
    return str(x).startswith("HLA")


def _per_peptide(S, known):
    """S: peptides x alleles scores; known: list of lists of allele column indices (never empty)."""
    order = np.argsort(-S, axis=1)
    rank_of = np.empty_like(order); rows = np.arange(S.shape[0])[:, None]
    rank_of[rows, order] = np.arange(S.shape[1])[None, :]
    best = np.array([rank_of[i, k].min() for i, k in enumerate(known)])
    return {"mrr": 1.0 / (best + 1), "top1": (best < 1).astype(float), "top5": (best < 5).astype(float),
            "recall5": np.array([np.mean(rank_of[i, k] < 5) for i, k in enumerate(known)])}


def rank_check_hla(d_val, d_train, n_pep, w, seed):
    """Like rank_check of train_mcnn.py, but only HLA alleles are candidates and only HLA alleles count as known."""
    pos = d_val[(d_val.label == 1) & d_val.mhc.astype(str).str.startswith("HLA")]
    pos = pos[~pos.pep.isin(set(te.pep))]
    peps = pos.pep.drop_duplicates()
    if len(peps) == 0:
        return {}, None
    peps = peps.sample(n=min(n_pep, len(peps)), random_state=seed)
    _W = pd.read_csv(args.data, usecols=["mhc", "pep", "label"], keep_default_na=False, na_values=[""])
    _W = _W[(_W.label == 1) & _W.mhc.astype(str).str.startswith("HLA") & _W.pep.isin(set(peps))]
    truth = _W.groupby("pep").mhc.apply(set)  # whole-table truth: all HLA positives of the peptide, any split
    first = d_val[d_val.pep.isin(peps)].drop_duplicates("pep").set_index("pep")
    alleles = sorted(x for x in d_train.mhc.unique() if _is_hla(x))
    col = {x: j for j, x in enumerate(alleles)}
    cnt = d_train[d_train.label == 1].mhc.value_counts()
    prior = np.array([np.log1p(cnt.get(x, 0)) for x in alleles])
    grid = pd.DataFrame({"mhc": np.tile(alleles, len(peps)), "pep": np.repeat(peps.values, len(alleles))})
    grid["left"] = first.left.reindex(grid.pep).values; grid["right"] = first.right.reindex(grid.pep).values
    grid["label"] = 0
    p = predict(grid).reshape(len(peps), len(alleles))
    z = np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1))  # logit
    known = [[col[x] for x in truth[pep] if x in col] for pep in peps.values]
    keep = np.array([i for i, k in enumerate(known) if k])  # a known allele that is absent from this fold's training data cannot be ranked
    if len(keep) == 0:
        return {}, None
    kn = [known[i] for i in keep]
    pp = {"pep": np.array([str(x) for x in peps.values[keep]], dtype=str), "n_known": np.array([len(k) for k in kn])}
    for name, sc in (("", z[keep]), ("_prior", z[keep] + w * prior)):
        for m, v in _per_peptide(sc, kn).items():
            pp[m + name] = v
    out = {"rank_peptides": int(len(keep)), "n_alleles": int(len(alleles)),
           "multi_share": float((pp["n_known"] > 1).mean()), "n_known_mean": float(pp["n_known"].mean())}
    for m in ("mrr", "top1", "top5", "recall5"):
        out[m] = float(pp[m].mean()); out[m + "_prior"] = float(pp[m + "_prior"].mean())
    return out, pp


_t0 = _t.time()
_r, _pp = rank_check_hla(va, tr, args.rank_n, args.prior_w, args.seed)
_row = {"tag": args.tag, "config": __CONFIG__, "fold": args.fold, "rank_n": args.rank_n, "prior_w": args.prior_w,
        "minutes": round((_t.time() - _t0) / 60, 2)}
_row.update(_r)
os.makedirs(__PPDIR__, exist_ok=True)
if _pp is not None:
    np.savez_compressed(os.path.join(__PPDIR__, args.tag + "_n" + str(args.rank_n) + ".npz"), **_pp)
_new = not os.path.exists(__OUTCSV__)
with open(__OUTCSV__, "a", newline="") as _f:
    _w = csv.DictWriter(_f, fieldnames=__COLS__, extrasaction="ignore")
    if _new: _w.writeheader()
    _w.writerow(_row)
print("rescored", args.tag, _row, flush=True)
'''


def build_tail(tag):
    return (HELPER.replace("__CONFIG__", repr(cfg_of(tag))).replace("__PPDIR__", repr(PP_DIR))
            .replace("__OUTCSV__", repr(OUT_CSV)).replace("__COLS__", repr(COLS)))


if a.one:
    import pandas as pd
    d = pd.read_csv(MAIN_CSV, dtype=str, keep_default_na=False)
    row = d[(d.tag == a.one) & (d.row_type == "best_val")]
    if row.empty:
        import json
        jp = os.path.join(a.outdir, f"run_{a.one}.json")
        if not os.path.exists(jp):
            sys.exit(f"no best_val row for {a.one} in {MAIN_CSV} and no {jp}")
        js = json.load(open(jp))
        js = js.get("args", js)
        r = {k: ("-".join(map(str, v)) if isinstance(v, list) else str(v)) for k, v in js.items()}
        print(f"settings for {a.one} taken from {jp}", flush=True)
    else:
        r = row.iloc[-1]
    argv = ["train_mcnn.py", "--tag", a.one, "--outdir", a.outdir, "--rank_n", str(a.rank_n), "--prior_w", str(a.prior_w)]
    for k in ["data", "seqs", "esm", "tiny", "use_flanks", "mcnn", "filters", "hidden", "dropout", "region", "max_train",
              "max_eval", "seed", "mode", "n_folds", "fold", "workers", "amp"]:
        if k in r and r[k] != "":
            argv += [f"--{k}", r[k]]
    if "windows" in r and r["windows"] != "":
        argv += ["--windows", *r["windows"].split("-")]
    sys.argv = argv
    src = open(TRAIN).read()
    marker = "# ---------------- all-allele ranking loss ----------------"
    assert marker in src, "train_mcnn.py layout changed: marker not found"
    head = src.split(marker)[0]
    exec(compile(head + build_tail(a.one), "train_mcnn_rescore", "exec"), {"__name__": "__main__", "__file__": TRAIN})
    sys.exit(0)

if a.summary:
    import numpy as np, pandas as pd
    d = pd.read_csv(OUT_CSV)
    d = d.sort_values("rank_n").drop_duplicates("tag", keep="last")
    m = METRICS + [x + "_prior" for x in METRICS]
    g = d.groupby("config")
    t = g[m].mean().join(g[m].std(ddof=1), rsuffix="_sd").join(g.size().rename("folds")).join(g.rank_peptides.mean().rename("peptides"))
    if os.path.exists(MAIN_CSV):
        b = pd.read_csv(MAIN_CSV)
        b = b[b.row_type == "best_val"].copy()
        b["config"] = b.tag.str.replace(r"_f\d+$", "", regex=True)
        t = t.join(b.groupby("config").auc.mean().rename("auc"))
    t = t.sort_values("mrr", ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    cols = [c for c in ["auc", "mrr", "mrr_sd", "top1", "top1_sd", "top5", "recall5", "mrr_prior", "top1_prior", "top5_prior",
                        "recall5_prior", "folds", "peptides"] if c in t.columns]
    print(t[cols].round(4).to_string())
    if a.ref and a.ref in set(d.config):
        print(f"\npaired differences against {a.ref} (same folds; mean +/- SD over folds)")
        ref = d[d.config == a.ref].set_index("fold")
        for c in sorted(set(d.config) - {a.ref}):
            x = d[d.config == c].set_index("fold")
            f = sorted(set(x.index) & set(ref.index))
            if len(f) < 2: continue
            for k in ["mrr", "top1", "recall5"]:
                z = (x.loc[f, k] - ref.loc[f, k]).values
                print(f"{c:>12} {k:>8}: {z.mean():+.4f} +/- {z.std(ddof=1):.4f}   (n folds {len(f)}, wins {int((z > 0).sum())})")
    sys.exit(0)

if a.pooled:
    import numpy as np, pandas as pd
    rng = np.random.default_rng(0)
    d = pd.read_csv(OUT_CSV)
    d = d[d.rank_n == a.rank_n].drop_duplicates("tag", keep="last")

    def load(cfg):
        """per-peptide arrays pooled over folds, keyed by (fold, peptide)."""
        parts = []
        for _, r in d[d.config == cfg].iterrows():
            f = os.path.join(PP_DIR, f"{r.tag}_n{a.rank_n}.npz")
            if os.path.exists(f):
                z = np.load(f, allow_pickle=False)
                df = pd.DataFrame({k: z[k] for k in z.files})
                df["key"] = str(int(r.fold)) + "|" + df["pep"].astype(str)
                parts.append(df)
        return pd.concat(parts, ignore_index=True) if parts else None

    def ci(v):
        idx = rng.integers(0, len(v), size=(a.boot, len(v)))
        bs = v[idx].mean(axis=1)
        return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    data = {c: load(c) for c in sorted(set(d.config))}
    data = {c: v for c, v in data.items() if v is not None}
    print(f"pooled over folds, {a.rank_n} peptides per fold requested; 95% bootstrap CI over peptides ({a.boot} resamples)\n")
    for c, v in data.items():
        print(f"{c}  (peptides {len(v)})")
        for m in METRICS:
            for suffix, label in (("", "model"), ("_prior", "model + prior")):
                mean, lo, hi = ci(v[m + suffix].values)
                print(f"   {m + suffix:>14}: {mean:.3f} ({lo:.3f}-{hi:.3f})   [{label}]")
    if a.ref in data:
        print(f"\npaired differences against {a.ref} (same fold and peptide; bootstrap over peptides)")
        ref = data[a.ref].drop_duplicates("key").set_index("key")
        for c, v in data.items():
            if c == a.ref: continue
            x = v.drop_duplicates("key").set_index("key")
            common = x.index.intersection(ref.index)
            if len(common) == 0:
                print(f"{c:>12}: no common peptides with {a.ref}; the same seed and data split are needed for a paired comparison"); continue
            for m in METRICS:
                for suffix in ("", "_prior"):
                    z = (x.loc[common, m + suffix] - ref.loc[common, m + suffix]).values
                    mean, lo, hi = ci(z)
                    print(f"{c:>12} {m + suffix:>14}: {mean:+.4f} ({lo:+.4f} to {hi:+.4f})   n={len(common)}")
    sys.exit(0)

tags = list(a.tags)
for c in a.configs:
    found = sorted(glob.glob(os.path.join(a.outdir, f"model_{c}_f*.pt")))
    tags += [os.path.basename(p)[len("model_"):-len(".pt")] for p in found]
if not tags:
    sys.exit("give --tags or --configs (or --summary / --pooled)")
if os.path.exists(OUT_CSV):  # never mix layouts
    with open(OUT_CSV) as f:
        old = f.readline().strip().split(",")
    if old != COLS:
        os.rename(OUT_CSV, OUT_CSV + ".old")
        print("old layout of", OUT_CSV, "kept as", OUT_CSV + ".old")
seen = done_pairs()
for t in dict.fromkeys(tags):
    if (t, str(a.rank_n)) in seen:
        print("skip", t, "(already scored)", flush=True); continue
    print("RESCORE", t, flush=True)
    subprocess.run([sys.executable, os.path.abspath(__file__), "--outdir", a.outdir, "--rank_n", str(a.rank_n),
                    "--prior_w", str(a.prior_w), "--one", t], check=True)
print("done; summary: python scripts/rank_eval_whole.py --outdir", a.outdir, "--summary   or   --pooled")