"""Score finished ranking-loss runs on ALL test peptides (amendment (f)), with paired comparisons, source-protein
cluster bootstrap and a train-test similarity breakdown.  One scoring per frozen model: the Table 2 sample of
3,000 peptides is read out of the same scores, so nothing is scored twice.

Needs (all already on the server): results/rankscores_m500_prot.npz + results/rank_m500_prot.json (joint model scores,
allele order, Table 9 sample), derived/el_train_dedup_split.csv, results/similarity_audit/similarity_peptides.csv
(optional, from scripts/similarity_audit.py), results/similarity_audit/baseline_nn_test.csv (optional, from
similarity_audit.py --baseline 1).

  # 1) smoke test (do NOT report): 20 peptides, GPU must be free
  python scripts/rank_test_all.py --outdir results/final --tags full_noflank_rank_s0 --limit 20
  # 2) scoring, once per frozen model (about 5 million peptide-allele pairs per model)
  python scripts/rank_test_all.py --outdir results/final --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2
  # 3) summary (CPU only)
  python scripts/rank_test_all.py --outdir results/final --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 --summary

Results: <outdir>/testall_<tag>.npz (scores S as logits, per-peptide metrics). Smoke runs get a smoke_ prefix.
Ground truth as in rank_alleles.py: alleles with a positive label for the peptide in the val + test union, HLA rows only.
Scores are logit(p) with p clipped to [1e-7, 1-1e-7]; the share of scores at the clip bounds is printed (clipped scores tie).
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
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--sim_csv", default="results/similarity_audit/similarity_peptides.csv")
ap.add_argument("--nn_csv", default="results/similarity_audit/baseline_nn_test.csv")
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
_alleles = [str(x) for x in _ref["alleles"]]
_d = pd.read_csv(args.data, keep_default_na=False, na_values=[""])
_d["is_hla"] = _d.is_hla.astype(str).eq("True")
_d = _d[_d.is_hla]
_pk = sorted(set(_d[(_d.split == "test") & (_d.label == 1)].pep))
if __LIMIT__:
    _pk = _pk[:__LIMIT__]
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
_out = os.path.join(args.outdir, __PRE__ + "testall_" + args.tag + ".npz")
np.savez_compressed(_out, S=_S.astype(np.float32), peptides=np.array(_pk), alleles=np.array(_alleles), n_known=_nk, **_m)
print("TESTALL", args.tag, "peptides", len(_pk), "alleles", len(_alleles),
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
    alleles = [str(x) for x in ref["alleles"]]
    d = pd.read_csv(a.data, keep_default_na=False, na_values=[""])
    d["is_hla"] = d.is_hla.astype(str).eq("True"); d = d[d.is_hla]
    aidx = {x: i for i, x in enumerate(alleles)}
    # ---- our scores on all test peptides
    ours, peps = [], None
    for t in a.tags:
        z = np.load(os.path.join(a.outdir, f"testall_{t}.npz"), allow_pickle=False)
        p = [str(x) for x in z["peptides"]]
        if peps is None:
            peps = p
        if p != peps or [str(x) for x in z["alleles"]] != alleles:
            sys.exit(f"{t}: peptides or alleles differ from the first tag; cannot pair")
        ours.append({k: z[k] for k in ["mrr", "hit1", "hit5", "hit10"]})
    if not ours:
        sys.exit("give --tags")
    n = len(peps)
    ks = d[(d.label == 1) & d.split.isin(["val", "test"])]
    ka = ks.groupby("pep").mhc.apply(lambda s_: sorted(set(aidx[x] for x in s_ if x in aidx)))
    known = [ka[p] for p in peps]
    multi = np.array([len(k) >= 2 for k in known])
    w_true = float(multi.mean())
    prior = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(alleles).fillna(0).values
    logprior = np.log(prior + 1.0)
    series = {"ours (mean of seeds)": {k: np.mean([o[k] for o in ours], axis=0) for k in ours[0]},
              "freq_prior": metrics(np.tile(logprior, (n, 1)), known)}
    if os.path.exists(a.nn_csv):
        nn = pd.read_csv(a.nn_csv).drop_duplicates("pep").set_index("pep")
        if all(p in nn.index for p in peps):
            x = nn.loc[peps]
            series["nearest_peptide"] = {"mrr": x.rr.values, "hit1": x.top1.values.astype(float), "hit5": x.top5.values.astype(float),
                                         "hit10": np.full(n, np.nan)}
        else:
            print("note: baseline_nn_test.csv does not cover all test peptides; nearest-peptide baseline skipped")
    # ---- weights (rule i: true multi-allele share) and clusters (source proteins)
    wt = np.where(multi, w_true / max(multi.sum(), 1), (1 - w_true) / max((~multi).sum(), 1))
    tp = d[(d.split == "test") & (d.label == 1)].groupby("pep").prot.agg(lambda s_: s_.value_counts().index[0])
    cid = pd.factorize(pd.Series(peps).map(tp))[0]
    if (cid < 0).any():
        sys.exit("some test peptides have no source protein")
    G = int(cid.max()) + 1
    rng = np.random.default_rng(a.seed)
    CIDX = rng.integers(0, G, size=(a.boot, G))
    SW = np.bincount(cid, weights=wt, minlength=G)

    def ci(x, wts=None, mask=None):
        ww = wt if wts is None else wts
        sv = np.bincount(cid, weights=ww * x, minlength=G); sw = np.bincount(cid, weights=ww, minlength=G)
        bs = sv[CIDX].sum(axis=1) / sw[CIDX].sum(axis=1)
        return float((ww * x).sum() / ww.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    def fmt(x, **kw):
        m, lo, hi = ci(x, **kw)
        return f"{m:.3f} ({lo:.3f}-{hi:.3f})"

    print(f"{n} test peptides ({int(multi.sum())} with >= 2 known alleles; true multi share {w_true:.3f}); "
          f"{G} source proteins; weighted MRR = true share x multi mean + (1 - share) x single mean (rule i)")
    print(f"95% intervals resample SOURCE PROTEINS ({a.boot} resamples); they do not include seed variance\n")
    pw = [float((wt * o["mrr"]).sum()) for o in ours]
    print("per-seed weighted MRR:", ", ".join(f"{t}: {v:.4f}" for t, v in zip(a.tags, pw)),
          f"| SD over seeds {np.std(pw, ddof=1):.4f}" if len(pw) > 1 else "")
    for m in ["mrr", "hit1", "hit5", "hit10"]:
        print(f"\n{m}, weighted")
        for name, s_ in series.items():
            if np.isnan(s_[m]).any():
                continue
            print(f"   {name:22s} {fmt(s_[m])}")
    print("\nMRR by stratum (point estimates)")
    for name, s_ in series.items():
        print(f"   {name:22s} multi {s_['mrr'][multi].mean():.3f}   single {s_['mrr'][~multi].mean():.3f}")
    print("\npaired differences in weighted MRR (same peptides; cluster bootstrap)")
    o = series["ours (mean of seeds)"]["mrr"]
    for name in series:
        if name == "ours (mean of seeds)":
            continue
        m, lo, hi = ci(o - series[name]["mrr"])
        print(f"   ours - {name}: {m:+.4f} ({lo:+.4f} to {hi:+.4f})" + ("  <- reference point of rule (iii)" if name == "freq_prior" else ""))
    for t, oo in zip(a.tags, ours):
        m, lo, hi = ci(oo["mrr"] - series["freq_prior"]["mrr"])
        print(f"   {t} - freq_prior: {m:+.4f} ({lo:+.4f} to {hi:+.4f})")
    # ---- similarity strata (amendment d)
    if os.path.exists(a.sim_csv):
        sm = pd.read_csv(a.sim_csv)
        sm = sm[sm.split == "test"].drop_duplicates("pep").set_index("pep")
        md = sm.min_dist.reindex(peps).values
        print("\nMRR by train-test similarity (nearest same-length training positive peptide; Hamming distance)")
        for lab, mk in [("1 substitution", md == 1), ("2 substitutions", md == 2), ("none within 2", md == 3)]:
            if mk.sum() == 0:
                continue
            ww = wt * mk
            line = [f"   {lab:16s} n={int(mk.sum()):6d}"]
            for name, s_ in series.items():
                line.append(f"{name} {fmt(s_['mrr'], wts=ww)}")
            print(" | ".join(line))
            # paired differences inside the stratum (same peptides; clusters resampled)
            o_ = series["ours (mean of seeds)"]["mrr"]
            for name in series:
                if name == "ours (mean of seeds)" or np.isnan(series[name]["mrr"]).any():
                    continue
                m, lo, hi = ci(o_ - series[name]["mrr"], wts=ww)
                print(f"      paired: ours - {name}: {m:+.4f} ({lo:+.4f} to {hi:+.4f})")
            for t, oo in zip(a.tags, ours):
                m, lo, hi = ci(oo["mrr"] - series["nearest_peptide"]["mrr"], wts=ww) if "nearest_peptide" in series else (float("nan"),) * 3
                print(f"      paired: {t} - nearest_peptide: {m:+.4f} ({lo:+.4f} to {hi:+.4f})")
        print(f"   (weights are uniform over test peptides: {bool(np.allclose(wt, wt[0]))}; with the true multi share a stratum value is the plain mean of its peptides)")
    else:
        print("\n(no similarity file; run scripts/similarity_audit.py first for the amendment (d) breakdown)")
    # ---- Table 9 sample read out of the same scores
    rp = [str(x) for x in ref["peptides"]]
    pos = {p: i for i, p in enumerate(peps)}
    if all(p in pos for p in rp):
        ix = np.array([pos[p] for p in rp])
        S_ref = ref["S"].astype(np.float64); alpha = float(rj["alpha"]); w9 = float(rj["multi_share_in_split"])
        kn9 = [known[i] for i in ix]
        m9 = np.array([len(k) >= 2 for k in kn9]); bi = np.where(m9)[0]; si = np.where(~m9)[0]
        sr = {"joint": metrics(S_ref, kn9), "joint+prior": metrics(S_ref + alpha * logprior[None, :], kn9),
              "ours (mean of seeds)": {k: v[ix] for k, v in series["ours (mean of seeds)"].items()},
              "freq_prior": {k: v[ix] for k, v in series["freq_prior"].items()}}
        rg = np.random.default_rng(a.seed)
        bidx = rg.integers(0, len(bi), size=(a.boot, len(bi))); sidx = rg.integers(0, len(si), size=(a.boot, len(si)))

        def b9(x):
            return w9 * x[bi][bidx].mean(axis=1) + (1 - w9) * x[si][sidx].mean(axis=1)

        def wm(x):
            return w9 * x[bi].mean() + (1 - w9) * x[si].mean()

        print(f"\nTable 9 sample ({len(rp)} peptides: {len(bi)} multi, {len(si)} single; true share {w9:.3f}); strata resampled separately, peptide bootstrap")
        for name, s_ in sr.items():
            v = b9(s_["mrr"])
            print(f"   {name:22s} MRR {wm(s_['mrr']):.3f} ({np.percentile(v, 2.5):.3f}-{np.percentile(v, 97.5):.3f})")
        for b_, note in [("joint+prior", "rule (iv)"), ("joint", ""), ("freq_prior", "")]:
            x = sr["ours (mean of seeds)"]["mrr"] - sr[b_]["mrr"]; v = b9(x)
            print(f"   ours - {b_}: {wm(x):+.4f} ({np.percentile(v, 2.5):+.4f} to {np.percentile(v, 97.5):+.4f})  {note}")
    else:
        print("\n(the Table 2 sample is not contained in the test peptide list; sample readout skipped)")
    print("\nGround truth is incomplete, so every value is a lower bound.")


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