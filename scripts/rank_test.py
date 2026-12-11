"""Score finished ranking-loss runs on the Table 9 test benchmark (the SAME 3,000 test peptides and allele list that
rank_alleles.py used for the joint model), and compare them with the joint model by paired bootstrap.

Why this exists: rank_eval.py scores validation peptides only; rank_alleles.py can only load train_el.py checkpoints.

Peptides, allele order and the joint model's scores are read from the npz that rank_alleles.py saved
(default results/rankscores_m500_prot.npz, results/rank_m500_prot.json), so the sample is identical and no random draw is
repeated. Ground truth is built exactly as in rank_alleles.py select(): alleles with a positive label for the peptide in
the val + test union, HLA rows only. Flanks come from the peptide's test-split row, as in rank_alleles.py.

  # 1) smoke test (do NOT report): 20 peptides
  python scripts/rank_test.py --outdir results/final --tags final_rank_s0 --limit 20
  # 2) scoring, once per frozen model (GPU must be free)
  python scripts/rank_test.py --outdir results/final --tags final_rank_s0 final_rank_s1 final_rank_s2
  # 3) summary and paired intervals (CPU only)
  python scripts/rank_test.py --outdir results/final --tags final_rank_s0 final_rank_s1 final_rank_s2 --summary

Results: <outdir>/test_rank_<tag>.npz (scores S as logits, per-peptide metrics). Smoke runs get a smoke_ prefix.
Scores of our model are logit(p) with p clipped to [1e-7, 1-1e-7], as in rank_eval.py; the fraction of scores at the
clip bounds is printed because clipped scores tie.
"""
import argparse, os, subprocess, sys, json

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--tags", nargs="*", default=[])
ap.add_argument("--ref_npz", default="results/rankscores_m500_prot.npz")
ap.add_argument("--ref_json", default="results/rank_m500_prot.json")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--limit", type=int, default=0, help="smoke test: first N peptides only; files get a smoke_ prefix")
ap.add_argument("--one", default="", help="internal: score one tag in this process")
ap.add_argument("--summary", action="store_true")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train_mcnn.py")
MAIN_CSV = os.path.join(a.outdir, "results_mcnn_all.csv")
PRE = "smoke_" if a.limit else ""

# Runs inside the namespace of train_mcnn.py (needs net, predict, dev, args, np, pd, torch, os).
HELPER = r'''
import time as _t
_t0 = _t.time()
net.load_state_dict(torch.load(os.path.join(args.outdir, "model_" + args.tag + ".pt"), map_location=dev))
_ref = np.load(__REFNPZ__, allow_pickle=False)
_pk = [str(x) for x in _ref["peptides"]]
_alleles = [str(x) for x in _ref["alleles"]]
if __LIMIT__:
    _pk = _pk[:__LIMIT__]
_d = pd.read_csv(args.data, keep_default_na=False, na_values=[""])
_d["is_hla"] = _d.is_hla.astype(str).eq("True")
_d = _d[_d.is_hla]
_aidx = {x: i for i, x in enumerate(_alleles)}
_ks = _d[(_d.label == 1) & _d.split.isin(["val", "test"])]
_ka = _ks.groupby("pep").mhc.apply(lambda s: sorted(set(_aidx[x] for x in s if x in _aidx)))
_known = [_ka[p] for p in _pk]
_first = _d[(_d.split == "test") & (_d.label == 1)].drop_duplicates("pep").set_index("pep").loc[_pk, ["left", "right"]].fillna("")


def _metrics(S, known):
    order = np.argsort(-S, axis=1)
    rank_of = np.empty_like(order); rows = np.arange(S.shape[0])[:, None]
    rank_of[rows, order] = np.arange(S.shape[1])[None, :]
    best = np.array([rank_of[i, k].min() for i, k in enumerate(known)])
    return {"mrr": 1.0 / (best + 1), "hit1": (best < 1).astype(float), "hit5": (best < 5).astype(float),
            "hit10": (best < 10).astype(float)}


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
_m = _metrics(_S, _known)
_edge = float(np.mean(np.abs(_S) > 16.0))
_nk = np.array([len(k) for k in _known])
_out = os.path.join(args.outdir, __PRE__ + "test_rank_" + args.tag + ".npz")
np.savez_compressed(_out, S=_S.astype(np.float32), peptides=np.array(_pk), alleles=np.array(_alleles), n_known=_nk, **_m)
print("TESTRANK", args.tag, "peptides", len(_pk), "alleles", len(_alleles),
      "MRR(unweighted mix) %.4f" % _m["mrr"].mean(), "hit@1 %.4f" % _m["hit1"].mean(),
      "share of scores at clip bound %.4f" % _edge, "minutes %.1f" % ((_t.time() - _t0) / 60), "->", _out, flush=True)
'''


def build_tail():
    return (HELPER.replace("__REFNPZ__", repr(a.ref_npz)).replace("__LIMIT__", str(int(a.limit)))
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
    exec(compile(head + "\n" + build_tail(), "train_mcnn_testrank", "exec"), {"__name__": "__main__", "__file__": TRAIN})


def metrics(S, known):
    import numpy as np
    order = np.argsort(-S, axis=1)
    rank_of = np.empty_like(order); rows = np.arange(S.shape[0])[:, None]
    rank_of[rows, order] = np.arange(S.shape[1])[None, :]
    best = np.array([rank_of[i, k].min() for i, k in enumerate(known)])
    return {"mrr": 1.0 / (best + 1), "hit1": (best < 1).astype(float), "hit5": (best < 5).astype(float),
            "hit10": (best < 10).astype(float)}


def summary():
    import numpy as np, pandas as pd
    ref = np.load(a.ref_npz, allow_pickle=False)
    rj = json.load(open(a.ref_json))
    peps = [str(x) for x in ref["peptides"]]
    alleles = [str(x) for x in ref["alleles"]]
    S_ref = ref["S"].astype(np.float64)
    alpha = float(rj["alpha"]); w = float(rj["multi_share_in_split"])
    d = pd.read_csv(a.data, keep_default_na=False, na_values=[""])
    d["is_hla"] = d.is_hla.astype(str).eq("True"); d = d[d.is_hla]
    aidx = {x: i for i, x in enumerate(alleles)}
    ks = d[(d.label == 1) & d.split.isin(["val", "test"])]
    ka = ks.groupby("pep").mhc.apply(lambda s: sorted(set(aidx[x] for x in s if x in aidx)))
    known = [ka[p] for p in peps]
    prior = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(alleles).fillna(0).values
    logprior = np.log(prior + 1.0)
    is_multi = np.array([len(k) >= 2 for k in known])
    bi = np.where(is_multi)[0]; si = np.where(~is_multi)[0]
    series = {"joint": metrics(S_ref, known), "joint+prior": metrics(S_ref + alpha * logprior[None, :], known),
              "freq_prior": metrics(np.tile(logprior, (len(peps), 1)), known)}
    ours = []
    for t in a.tags:
        z = np.load(os.path.join(a.outdir, f"test_rank_{t}.npz"), allow_pickle=False)
        if [str(x) for x in z["peptides"]] != peps or [str(x) for x in z["alleles"]] != alleles:
            sys.exit(f"{t}: peptides or alleles differ from the reference npz; cannot pair")
        ours.append({k: z[k] for k in ["mrr", "hit1", "hit5", "hit10"]})
    if not ours:
        sys.exit("give --tags")
    series["ours (mean of seeds)"] = {k: np.mean([o[k] for o in ours], axis=0) for k in ours[0]}
    print(f"{len(peps)} peptides ({len(bi)} multi-allele, {len(si)} single); true multi share {w:.3f}; joint prior alpha {alpha}")
    print("weighted = true multi share x multi-allele mean + (1 - share) x single-allele mean (rule i)\n")

    def wmean(x):
        return w * x[bi].mean() + (1 - w) * x[si].mean()

    rng = np.random.default_rng(a.seed)
    B = a.boot
    bidx = rng.integers(0, len(bi), size=(B, len(bi))); sidx = rng.integers(0, len(si), size=(B, len(si)))

    def boot(x):
        xb = x[bi][bidx].mean(axis=1); xs = x[si][sidx].mean(axis=1)
        return w * xb + (1 - w) * xs

    def fmt(x):
        v = boot(x)
        return f"{wmean(x):.3f} ({np.percentile(v, 2.5):.3f}-{np.percentile(v, 97.5):.3f})"

    print("per-seed weighted MRR:", ", ".join(f"{t}: {wmean(o['mrr']):.4f}" for t, o in zip(a.tags, ours)),
          f"| SD over seeds {np.std([wmean(o['mrr']) for o in ours], ddof=1):.4f}" if len(ours) > 1 else "")
    for m in ["mrr", "hit1", "hit5", "hit10"]:
        print(f"\n{m}, weighted, 95% bootstrap CI over peptides ({B} resamples, strata resampled separately)")
        for name, s in series.items():
            print(f"   {name:22s} {fmt(s[m])}")
    print("\nMRR by stratum (point estimates)")
    for name, s in series.items():
        print(f"   {name:22s} multi {s['mrr'][bi].mean():.3f}   single {s['mrr'][si].mean():.3f}")
    print("\npaired differences in weighted MRR (same peptides; bootstrap over peptides)")
    o = series["ours (mean of seeds)"]
    for a_, b_, note in [("ours (mean of seeds)", "joint+prior", "rule (iv)"), ("ours (mean of seeds)", "joint", ""),
                         ("ours (mean of seeds)", "freq_prior", ""), ("joint+prior", "freq_prior", "")]:
        x = series[a_]["mrr"] - series[b_]["mrr"]
        v = boot(x)
        print(f"   {a_} - {b_}: {wmean(x):+.4f} ({np.percentile(v, 2.5):+.4f} to {np.percentile(v, 97.5):+.4f})  {note}")
    print("\nCaveat: intervals resample peptides, not proteins; seeds average per-peptide MRR, so the interval does not")
    print("include seed variance. Ground truth is incomplete, so all values are lower bounds.")


if a.one:
    one(a.one)
    sys.exit(0)
if a.summary:
    summary()
    sys.exit(0)
if not a.tags:
    sys.exit("give --tags (or --summary)")
for t in dict.fromkeys(a.tags):
    out = os.path.join(a.outdir, PRE + "test_rank_" + t + ".npz")
    if os.path.exists(out):
        print("skip", t, "(already scored:", out + ")", flush=True); continue
    print("SCORE", t, flush=True)
    cmd = [sys.executable, os.path.abspath(__file__), "--outdir", a.outdir, "--ref_npz", a.ref_npz,
           "--ref_json", a.ref_json, "--data", a.data, "--limit", str(a.limit), "--one", t]
    subprocess.run(cmd, check=True)
print("done; summary: python scripts/rank_test.py --outdir", a.outdir, "--tags", *a.tags, "--summary")