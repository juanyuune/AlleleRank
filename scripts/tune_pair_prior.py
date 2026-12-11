"""Tune the allele-prior weight w of the full-data PAIR-WISE models on validation peptides, then compare
AlleleRank (ranking loss, no prior) with 'pair-wise + prior' at the tuned w on the common validation list.

Why: rescore_rank.csv shows prior_w = 0.5 (the default) for the full-data pair-wise models. 0.5 was chosen for the
500,000-pair joint model; it was never tuned for the full-data pair-wise models, so 'pair-wise + prior' may be a weaker
baseline than it could be. This script uses VALIDATION peptides only. The test split is not read as ground truth
beyond the val+test union of known alleles, which is the rule used everywhere else (and no test peptide is scored).

  # 1) smoke test (do NOT report): 20 peptides
  python scripts/tune_pair_prior.py score --tags full_pair_s0 --limit 20
  # 2) scoring on the GPU (about 12,000 peptides x 156 alleles per model; 2,000 peptides took about 4 minutes)
  python scripts/tune_pair_prior.py score --tags full_pair_s0 full_pair_s1 full_pair_s2
  # 3) analysis (CPU)
  python scripts/tune_pair_prior.py analyze --tags full_pair_s0 full_pair_s1 full_pair_s2

Outputs: <outdir>/valscores_<tag>.npz (scores S as logits, peptides, alleles, n_list0).
The first n_list0 rows are the common validation list (the 2,000 peptides of results/final_list0/rescore_pp/*.npz);
the remaining rows are tuning peptides drawn at random from the other validation peptides (seed 0).
"""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["score", "analyze"])
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--tags", nargs="*", default=[])
ap.add_argument("--ref_npz", default="results/rankscores_m500_prot.npz", help="only for the allele order")
ap.add_argument("--list0", default="results/final_list0/rescore_pp/full_pair_s0_n2000.npz", help="npz with key pep")
ap.add_argument("--rank_tags", nargs="*", default=["full_noflank_rank_s0", "full_noflank_rank_s1", "full_noflank_rank_s2"])
ap.add_argument("--rank_dir", default="results/final_list0/rescore_pp")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--n_tune", type=int, default=10000)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--one", default="")
ap.add_argument("--share", type=float, default=0.172, help="true multi-allele share (rule i)")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train_mcnn.py")
MAIN_CSV = os.path.join(a.outdir, "results_mcnn_all.csv")
PRE = "smoke_" if a.limit else ""
GRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]

# Runs inside the namespace of train_mcnn.py (needs net, predict, dev, args, np, pd, torch, os).
HELPER = r'''
import time as _t
_t0 = _t.time()
net.load_state_dict(torch.load(os.path.join(args.outdir, "model_" + args.tag + ".pt"), map_location=dev))
_alleles = [str(x) for x in np.load(__REFNPZ__, allow_pickle=False)["alleles"]]
_d = pd.read_csv(args.data, keep_default_na=False, na_values=[""])
_d["is_hla"] = _d.is_hla.astype(str).eq("True")
_d = _d[_d.is_hla]
_l0 = [str(x) for x in np.load(__LIST0__, allow_pickle=False)["pep"]]
_vpos = _d[(_d.split == "val") & (_d.label == 1)]
_testp = set(_d[(_d.split == "test") & (_d.label == 1)].pep)
_cand = sorted(set(_vpos.pep) - set(_l0) - _testp)
_rng = np.random.RandomState(0)
_tune = [str(x) for x in _rng.choice(_cand, size=min(__NTUNE__, len(_cand)), replace=False)]
_pk = _l0 + _tune
if __LIMIT__:
    _pk = _pk[:__LIMIT__]
_first = _vpos.drop_duplicates("pep").set_index("pep").loc[_pk, ["left", "right"]].fillna("")
_S = []
for _i in range(0, len(_pk), 500):
    _pp = _pk[_i:_i + 500]
    _g = pd.DataFrame({"mhc": np.tile(_alleles, len(_pp)), "pep": np.repeat(_pp, len(_alleles))})
    _g["left"] = np.repeat(_first.left.values[_i:_i + 500], len(_alleles))
    _g["right"] = np.repeat(_first.right.values[_i:_i + 500], len(_alleles))
    _g["label"] = 0
    _p = np.asarray(predict(_g), dtype=np.float64).reshape(len(_pp), len(_alleles))
    _S.append(np.log(np.clip(_p, 1e-7, 1 - 1e-7) / np.clip(1 - _p, 1e-7, 1)))
_S = np.concatenate(_S)
_out = os.path.join(args.outdir, __PRE__ + "valscores_" + args.tag + ".npz")
np.savez_compressed(_out, S=_S.astype(np.float32), peptides=np.array(_pk), alleles=np.array(_alleles),
                    n_list0=np.array(min(len(_l0), len(_pk))))
print("VALSCORES", args.tag, "peptides", len(_pk), "of which list0", min(len(_l0), len(_pk)),
      "share of scores at clip bound %.4f" % float(np.mean(np.abs(_S) > 16.0)),
      "minutes %.1f" % ((_t.time() - _t0) / 60), "->", _out, flush=True)
'''


def build_tail():
    return (HELPER.replace("__REFNPZ__", repr(a.ref_npz)).replace("__LIST0__", repr(a.list0))
            .replace("__NTUNE__", str(int(a.n_tune))).replace("__LIMIT__", str(int(a.limit)))
            .replace("__PRE__", repr(PRE)))


def one(tag):
    import pandas as pd
    d = pd.read_csv(MAIN_CSV, dtype=str, keep_default_na=False)
    row = d[(d.tag == tag) & (d.row_type == "best_val")]
    if row.empty:
        sys.exit(f"no best_val row for {tag} in {MAIN_CSV}")
    r = row.iloc[-1]
    argv = ["train_mcnn.py", "--tag", tag, "--outdir", a.outdir]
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
    exec(compile(head + "\n" + build_tail(), "train_mcnn_valscore", "exec"), {"__name__": "__main__", "__file__": TRAIN})


def mrr_of(S, known):
    import numpy as np
    order = np.argsort(-S, axis=1, kind="stable")
    rank_of = np.empty_like(order)
    rows = np.arange(S.shape[0])[:, None]
    rank_of[rows, order] = np.arange(S.shape[1])[None, :]
    best = np.array([rank_of[i, k].min() for i, k in enumerate(known)])
    return 1.0 / (best + 1)


def analyze():
    import numpy as np, pandas as pd
    ref = [str(x) for x in np.load(a.ref_npz, allow_pickle=False)["alleles"]]
    aidx = {x: i for i, x in enumerate(ref)}
    d = pd.read_csv(a.data, keep_default_na=False, na_values=[""])
    d["is_hla"] = d.is_hla.astype(str).eq("True")
    d = d[d.is_hla]
    prior = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(ref).fillna(0).values
    logprior = np.log(prior + 1.0)
    ks = d[(d.label == 1) & d.split.isin(["val", "test"])]
    ka = ks.groupby("pep").mhc.apply(lambda s: sorted(set(aidx[x] for x in s if x in aidx)))
    # ---- ranking-loss models on the common list (per-peptide MRR already saved)
    rk = [np.load(os.path.join(a.rank_dir, f"{t}_n2000.npz"), allow_pickle=False) for t in a.rank_tags]
    l0 = [str(x) for x in rk[0]["pep"]]
    for z in rk:
        if [str(x) for x in z["pep"]] != l0:
            sys.exit("ranking-loss files do not share one peptide list")
    nk_saved = np.asarray(rk[0]["n_known"])
    rank_mrr = np.mean([np.asarray(z["mrr"], dtype=float) for z in rk], axis=0)
    multi = nk_saved >= 2
    print(f"common list: {len(l0)} peptides, {int(multi.sum())} with >= 2 known alleles (rule i weights {a.share:.3f}/{1 - a.share:.3f})")
    rng = np.random.default_rng(a.seed)
    bi, si = np.where(multi)[0], np.where(~multi)[0]
    BI = rng.integers(0, len(bi), size=(a.boot, len(bi)))
    SI = rng.integers(0, len(si), size=(a.boot, len(si)))

    def wm(x):
        return a.share * x[bi].mean() + (1 - a.share) * x[si].mean()

    def ci(x):
        v = a.share * x[bi][BI].mean(axis=1) + (1 - a.share) * x[si][SI].mean(axis=1)
        return wm(x), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    def fmt(x, signed=False):
        m, lo, hi = ci(x)
        return (f"{m:+.4f} ({lo:+.4f} to {hi:+.4f})" if signed else f"{m:.4f} ({lo:.4f}-{hi:.4f})")

    print("AlleleRank (mean of three seeds), weighted MRR:", fmt(rank_mrr), "\n")
    per_tag = {}
    for t in a.tags:
        z = np.load(os.path.join(a.outdir, f"valscores_{t}.npz"), allow_pickle=False)
        peps = [str(x) for x in z["peptides"]]
        n0 = int(z["n_list0"])
        if peps[:n0] != l0:
            sys.exit(f"{t}: first {n0} peptides are not the common list")
        if [str(x) for x in z["alleles"]] != ref:
            sys.exit(f"{t}: allele order differs from the reference")
        S = z["S"].astype(np.float64)
        known = [ka[p] for p in peps]
        nk = np.array([len(k) for k in known])
        bad = int((nk[:n0] != nk_saved).sum())
        print(f"{t}: {len(peps) - n0} tuning peptides; known-allele counts differ from the saved ones for {bad} of {n0} list peptides")
        tune = {w: float(mrr_of(S[n0:] + w * logprior[None, :], known[n0:]).mean()) for w in GRID}
        best = max(GRID, key=lambda w: (tune[w], -w))
        print("   validation MRR on tuning peptides by w:", {k: round(v, 4) for k, v in tune.items()}, "-> tuned w =", best)
        lst = {w: mrr_of(S[:n0] + w * logprior[None, :], known[:n0]) for w in sorted(set([0.0, 0.5, best]))}
        per_tag[t] = {"best": best, "lst": lst}
        for w, x in lst.items():
            print(f"   common list, w = {w}: {fmt(x)}" + ("   <- tuned" if w == best else ""))
    ts = list(per_tag)
    pair_t = np.mean([per_tag[t]["lst"][per_tag[t]["best"]] for t in ts], axis=0)
    pair_5 = np.mean([per_tag[t]["lst"][0.5] for t in ts], axis=0)
    pair_0 = np.mean([per_tag[t]["lst"][0.0] for t in ts], axis=0)
    print("\nmean of seeds, weighted MRR on the common validation list")
    print("   pair-wise alone          ", fmt(pair_0))
    print("   pair-wise + prior, w=0.5 ", fmt(pair_5))
    print("   pair-wise + prior, tuned ", fmt(pair_t), " (w per seed: " + ", ".join(f"{t}: {per_tag[t]['best']}" for t in ts) + ")")
    print("   AlleleRank               ", fmt(rank_mrr))
    print("\npaired differences (same peptides, 2,000 bootstrap resamples within the two groups, peptide level)")
    print("   AlleleRank - pair-wise + prior (w = 0.5): ", fmt(rank_mrr - pair_5, True))
    print("   AlleleRank - pair-wise + prior (tuned w): ", fmt(rank_mrr - pair_t, True), "  <- rule (iv) against the tuned baseline")
    print("\nThe tuning peptides are disjoint from the common list. The intervals resample peptides, not source proteins, and"
          " do not include variation between seeds.")


if a.mode == "analyze":
    if not a.tags:
        sys.exit("give --tags")
    analyze()
    sys.exit(0)
if a.one:
    one(a.one)
    sys.exit(0)
if not a.tags:
    sys.exit("give --tags")
for t in dict.fromkeys(a.tags):
    out = os.path.join(a.outdir, PRE + "valscores_" + t + ".npz")
    if os.path.exists(out):
        print("skip", t, "(already scored:", out + ")", flush=True)
        continue
    print("SCORE", t, flush=True)
    cmd = [sys.executable, os.path.abspath(__file__), "score", "--outdir", a.outdir, "--ref_npz", a.ref_npz,
           "--list0", a.list0, "--data", a.data, "--n_tune", str(a.n_tune), "--limit", str(a.limit), "--one", t]
    subprocess.run(cmd, check=True)
print("done; analysis: python scripts/tune_pair_prior.py analyze --tags", *a.tags)