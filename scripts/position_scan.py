"""Position scan (post hoc, 14 December 2026): which peptide positions does AlleleRank rely on?

For each 9-residue test peptide, one position at a time is replaced by alanine and all 156 alleles are scored again.
Scores for the unchanged peptide are recomputed in the same run, so the comparison is paired and uses the same model state.
Peptides that already carry alanine at a position are left out of that position only.
The drop in the reciprocal rank of the best-ranked known allele (original minus substituted) is averaged with the same
weighting as the main analysis (true multi-allele share x multi mean + (1 - share) x single mean, rule i) and
summarised with a source-protein cluster bootstrap, as in scripts/rank_test_all.py.

This script is modelled on scripts/rank_test_all.py and runs inside the namespace of scripts/train_mcnn.py in the same way
(needs net, predict, dev, args, np, pd, torch, os there). It was run on the three final models (full_noflank_rank_s0, _s1, _s2) on 14-15 December 2026; the unchanged-peptide scores matched testall_*.npz exactly (max abs difference 0).

  # 1) smoke test (do NOT report): 20 peptides, GPU must be free
  python scripts/position_scan.py --outdir results/final --tags full_noflank_rank_s0 --limit 20
  # 2) scoring, once per frozen model (5,000 random 9-mers by default; about 7.8 million peptide-allele pairs per model)
  python scripts/position_scan.py --outdir results/final --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2
  # 3) summary (CPU only)
  python scripts/position_scan.py --outdir results/final --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 --summary

Results: <outdir>/posscan_<tag>.npz (smoke runs get a smoke_ prefix) and, from --summary, <outdir>/position_scan_summary.csv.
Scores are logit(p) with p clipped to [1e-7, 1-1e-7], as in rank_test_all.py.
"""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--tags", nargs="*", default=[])
ap.add_argument("--ref_npz", default="results/rankscores_m500_prot.npz")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--length", type=int, default=9, help="peptide length to scan")
ap.add_argument("--n", type=int, default=5000, help="random subset of test peptides of that length (0 = all)")
ap.add_argument("--sample_seed", type=int, default=20261214, help="seed of the random subset")
ap.add_argument("--limit", type=int, default=0, help="smoke test: first N peptides only; files get a smoke_ prefix")
ap.add_argument("--one", default="", help="internal: score one tag in this process")
ap.add_argument("--summary", action="store_true")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train_mcnn.py")
MAIN_CSV = os.path.join(a.outdir, "results_mcnn_all.csv")
PRE = "smoke_" if a.limit else ""

# Runs inside the namespace of train_mcnn.py.
HELPER = r'''
import time as _t
_t0 = _t.time()
net.load_state_dict(torch.load(os.path.join(args.outdir, "model_" + args.tag + ".pt"), map_location=dev))
_ref = np.load(__REFNPZ__, allow_pickle=False)
_alleles = [str(x) for x in _ref["alleles"]]
_d = pd.read_csv(args.data, keep_default_na=False, na_values=[""])
_d["is_hla"] = _d.is_hla.astype(str).eq("True")
_d = _d[_d.is_hla]
_LEN = __LEN__
_pk = sorted(p for p in set(_d[(_d.split == "test") & (_d.label == 1)].pep) if len(p) == _LEN)
print("test peptides of length", _LEN, ":", len(_pk), flush=True)
if __LIMIT__:
    _pk = _pk[:__LIMIT__]
elif __N__ and len(_pk) > __N__:
    _rng = np.random.default_rng(__SAMPLE_SEED__)
    _pk = sorted(_rng.choice(_pk, size=__N__, replace=False).tolist())
_aidx = {x: i for i, x in enumerate(_alleles)}
_ks = _d[(_d.label == 1) & _d.split.isin(["val", "test"])]
_ka = _ks.groupby("pep").mhc.apply(lambda s: sorted(set(_aidx[x] for x in s if x in _aidx)))
_known = [_ka[p] for p in _pk]
_first = _d[(_d.split == "test") & (_d.label == 1)].drop_duplicates("pep").set_index("pep").loc[_pk, ["left", "right"]].fillna("")
_lf, _rt = _first.left.values, _first.right.values


def _rr(S, known):
    order = np.argsort(-S, axis=1)
    rank_of = np.empty_like(order); rows = np.arange(S.shape[0])[:, None]
    rank_of[rows, order] = np.arange(S.shape[1])[None, :]
    best = np.array([rank_of[i, k].min() for i, k in enumerate(known)])
    return 1.0 / (best + 1)


def _score(peps, L, R):
    out = []
    for i in range(0, len(peps), 500):
        pp = peps[i:i + 500]
        g = pd.DataFrame({"mhc": np.tile(_alleles, len(pp)), "pep": np.repeat(pp, len(_alleles))})
        g["left"] = np.repeat(L[i:i + 500], len(_alleles))
        g["right"] = np.repeat(R[i:i + 500], len(_alleles))
        g["label"] = 0
        p = np.asarray(predict(g), dtype=np.float64).reshape(len(pp), len(_alleles))
        out.append(np.log(np.clip(p, 1e-7, 1 - 1e-7) / np.clip(1 - p, 1e-7, 1)))
    return np.concatenate(out)


_rr0 = _rr(_score(_pk, _lf, _rt), _known)
_rrp = np.full((len(_pk), _LEN), np.nan)
for _pos in range(_LEN):
    _idx = [i for i, p in enumerate(_pk) if p[_pos] != "A"]
    if not _idx:
        continue
    _var = [_pk[i][:_pos] + "A" + _pk[i][_pos + 1:] for i in _idx]
    _rrp[_idx, _pos] = _rr(_score(_var, _lf[_idx], _rt[_idx]), [_known[i] for i in _idx])
    print("position", _pos + 1, "scored", len(_idx), "peptides", "minutes %.1f" % ((_t.time() - _t0) / 60), flush=True)
_nk = np.array([len(k) for k in _known])
_out = os.path.join(args.outdir, __PRE__ + "posscan_" + args.tag + ".npz")
np.savez_compressed(_out, peptides=np.array(_pk), rr_orig=_rr0, rr_pos=_rrp, n_known=_nk, length=_LEN)
print("POSSCAN", args.tag, "peptides", len(_pk), "MRR(unweighted mix, original) %.4f" % _rr0.mean(), "->", _out, flush=True)
'''


def build_tail():
    return (HELPER.replace("__REFNPZ__", repr(a.ref_npz)).replace("__LIMIT__", str(int(a.limit)))
            .replace("__PRE__", repr(PRE)).replace("__LEN__", str(int(a.length))).replace("__N__", str(int(a.n)))
            .replace("__SAMPLE_SEED__", str(int(a.sample_seed))))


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
    exec(compile(head + "\n" + build_tail(), "train_mcnn_posscan", "exec"), {"__name__": "__main__", "__file__": TRAIN})


def summary():
    import numpy as np, pandas as pd
    ref = np.load(a.ref_npz, allow_pickle=False)
    alleles = [str(x) for x in ref["alleles"]]
    aidx = {x: i for i, x in enumerate(alleles)}
    d = pd.read_csv(a.data, keep_default_na=False, na_values=[""])
    d["is_hla"] = d.is_hla.astype(str).eq("True"); d = d[d.is_hla]
    if not a.tags:
        sys.exit("give --tags")
    zs = [np.load(os.path.join(a.outdir, f"posscan_{t}.npz"), allow_pickle=False) for t in a.tags]
    peps = [str(x) for x in zs[0]["peptides"]]
    L = int(zs[0]["length"])
    for t, z in zip(a.tags, zs):
        if [str(x) for x in z["peptides"]] != peps:
            sys.exit(f"{t}: peptides differ from the first tag; cannot pair")
    n = len(peps)
    # true multi-allele share over ALL HLA test peptides (rule i), not only the scanned subset
    ks = d[(d.label == 1) & d.split.isin(["val", "test"])]
    ka_all = ks.groupby("pep").mhc.apply(lambda s_: len(set(aidx[x] for x in s_ if x in aidx)))
    test_all = sorted(set(d[(d.split == "test") & (d.label == 1)].pep))
    w_true = float((ka_all.reindex(test_all).values >= 2).mean())
    multi = np.array([int(ka_all[p]) >= 2 for p in peps])
    tp = d[(d.split == "test") & (d.label == 1)].groupby("pep").prot.agg(lambda s_: s_.value_counts().index[0])
    cid = pd.factorize(pd.Series(peps).map(tp))[0]
    if (cid < 0).any():
        sys.exit("some scanned peptides have no source protein")
    G = int(cid.max()) + 1
    rng = np.random.default_rng(a.seed)
    CIDX = rng.integers(0, G, size=(a.boot, G))
    rr0 = np.mean([z["rr_orig"] for z in zs], axis=0)
    rrp = np.mean([z["rr_pos"] for z in zs], axis=0)  # NaN stays NaN where alanine was already present
    print(f"{n} scanned peptides of length {L}, {int(multi.sum())} with >= 2 known alleles; true multi share over all "
          f"test peptides {w_true:.3f}; {G} source proteins; {len(zs)} seed(s); 95% intervals resample source proteins "
          f"({a.boot} resamples) and omit seed variance")
    # sanity check against the full test scoring, where it exists
    for t in a.tags:
        f = os.path.join(a.outdir, f"testall_{t}.npz")
        if os.path.exists(f):
            tz = np.load(f, allow_pickle=False)
            tpep = {str(p): i for i, p in enumerate(tz["peptides"])}
            if all(p in tpep for p in peps):
                ref_rr = tz["mrr"][[tpep[p] for p in peps]]
                z = zs[a.tags.index(t)]
                print(f"check {t}: max |rr_orig - testall mrr| = {np.abs(z['rr_orig'] - ref_rr).max():.2e} "
                      f"(should be ~0; GPU non-determinism may leave tiny differences)")
    rows = []
    print("\nposition  n_changed  MRR original  MRR with alanine   drop (95% CI)")
    for pos in range(L):
        ok = ~np.isnan(rrp[:, pos])
        if ok.sum() < 20:
            print(f"   P{pos + 1:<2d}  too few peptides ({int(ok.sum())})"); continue
        wm_ = np.where(multi, w_true / max(multi[ok].sum(), 1), (1 - w_true) / max((~multi)[ok].sum(), 1))
        wt = np.where(ok, wm_, 0.0)
        x0 = np.where(ok, rr0, 0.0); x1 = np.where(ok, rrp[:, pos], 0.0)
        sw = np.bincount(cid, weights=wt, minlength=G)

        def est(x):
            sv = np.bincount(cid, weights=wt * x, minlength=G)
            return float((wt * x).sum() / wt.sum()), sv[CIDX].sum(axis=1) / sw[CIDX].sum(axis=1)
        m0, _ = est(x0); m1, _ = est(x1); dm, bs = est(x0 - x1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"   P{pos + 1:<2d}  {int(ok.sum()):8d}   {m0:11.3f}   {m1:13.3f}      {dm:+.3f} ({lo:+.3f} to {hi:+.3f})")
        per_seed = []
        for z in zs:
            e = np.where(ok, z["rr_orig"] - np.nan_to_num(z["rr_pos"][:, pos]), 0.0)
            per_seed.append(float((wt * e).sum() / wt.sum()))
        rows.append({"position": pos + 1, "n_changed": int(ok.sum()), "mrr_original": m0, "mrr_alanine": m1,
                     "drop": dm, "ci_lo": float(lo), "ci_hi": float(hi),
                     "drop_per_seed": ";".join(f"{v:.4f}" for v in per_seed)})
    pd.DataFrame(rows).to_csv(os.path.join(a.outdir, "position_scan_summary.csv"), index=False)
    print("\nper-seed drops are in position_scan_summary.csv. Ground truth is incomplete, so every MRR is a lower bound.")


if a.one:
    one(a.one)
    sys.exit(0)
if a.summary:
    summary()
    sys.exit(0)
if not a.tags:
    sys.exit("give --tags (or --summary)")
for t in dict.fromkeys(a.tags):
    print("SCORE", t, flush=True)
    cmd = [sys.executable, os.path.abspath(__file__), "--outdir", a.outdir, "--ref_npz", a.ref_npz,
           "--data", a.data, "--length", str(a.length), "--n", str(a.n), "--sample_seed", str(a.sample_seed),
           "--limit", str(a.limit), "--one", t]
    subprocess.run(cmd, check=True)
