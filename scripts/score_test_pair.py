"""Score the full-data PAIR-WISE models on all test peptides and compare them with AlleleRank (post-hoc amendment g).

The prior weight is NOT tuned here: it is fixed at the value tuned on validation peptides (1.0 for all three seeds,
2 December 2026), and w = 0.5 and w = 0 are shown for reference. No test score is used to choose anything.

  # 1) smoke test (do NOT report): 20 peptides
  python scripts/score_test_pair.py score --tags full_pair_s0 --limit 20
  # 2) scoring on the GPU (31,959 peptides x 156 alleles per model; about 1 h per model by the validation timing)
  python scripts/score_test_pair.py score --tags full_pair_s0 full_pair_s1 full_pair_s2
  # 3) analysis (CPU)
  python scripts/score_test_pair.py analyze --tags full_pair_s0 full_pair_s1 full_pair_s2 --rank_tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2

Peptides and allele order are taken from results/final/testall_mhcflurry.npz so that every method uses the same rows.
Flanks: the first test row of each peptide supplies left/right (as in the validation scoring). Ties are broken by allele
order (stable sort). Weights = true multi-allele share (rule i); intervals resample source proteins.
Outputs: <outdir>/testscores_<tag>.npz (S = logits, peptides, alleles).
"""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["score", "analyze"])
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--tags", nargs="*", default=[])
ap.add_argument("--rank_tags", nargs="*", default=["full_noflank_rank_s0", "full_noflank_rank_s1", "full_noflank_rank_s2"])
ap.add_argument("--ref_npz", default="results/final/testall_mhcflurry.npz", help="peptide list and allele order")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--w", type=float, default=1.0, help="prior weight tuned on validation peptides")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--one", default="")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train_mcnn.py")
MAIN_CSV = os.path.join(a.outdir, "results_mcnn_all.csv")
PRE = "smoke_" if a.limit else ""

HELPER = r'''
import time as _t
_t0 = _t.time()
net.load_state_dict(torch.load(os.path.join(args.outdir, "model_" + args.tag + ".pt"), map_location=dev))
_z = np.load(__REFNPZ__, allow_pickle=False)
_alleles = [str(x) for x in _z["alleles"]]
_pk = [str(x) for x in _z["peptides"]]
if __LIMIT__:
    _pk = _pk[:__LIMIT__]
_d = pd.read_csv(args.data, keep_default_na=False, na_values=[""])
_d["is_hla"] = _d.is_hla.astype(str).eq("True")
_d = _d[_d.is_hla]
_tpos = _d[(_d.split == "test") & (_d.label == 1)]
_first = _tpos.drop_duplicates("pep").set_index("pep").loc[_pk, ["left", "right"]].fillna("")
_S = []
for _i in range(0, len(_pk), 500):
    _pp = _pk[_i:_i + 500]
    _g = pd.DataFrame({"mhc": np.tile(_alleles, len(_pp)), "pep": np.repeat(_pp, len(_alleles))})
    _g["left"] = np.repeat(_first.left.values[_i:_i + 500], len(_alleles))
    _g["right"] = np.repeat(_first.right.values[_i:_i + 500], len(_alleles))
    _g["label"] = 0
    _p = np.asarray(predict(_g), dtype=np.float64).reshape(len(_pp), len(_alleles))
    _S.append(np.log(np.clip(_p, 1e-7, 1 - 1e-7) / np.clip(1 - _p, 1e-7, 1)))
    if (_i // 500) % 10 == 0:
        print("  ", args.tag, _i + len(_pp), "/", len(_pk), "minutes %.1f" % ((_t.time() - _t0) / 60), flush=True)
_S = np.concatenate(_S)
_out = os.path.join(args.outdir, __PRE__ + "testscores_" + args.tag + ".npz")
np.savez_compressed(_out, S=_S.astype(np.float32), peptides=np.array(_pk), alleles=np.array(_alleles))
print("TESTSCORES", args.tag, "peptides", len(_pk), "share at clip bound %.4f" % float(np.mean(np.abs(_S) > 16.0)),
      "minutes %.1f" % ((_t.time() - _t0) / 60), "->", _out, flush=True)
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
    exec(compile(head + "\n" + build_tail(), "train_mcnn_testscore", "exec"), {"__name__": "__main__", "__file__": TRAIN})


def analyze():
    import numpy as np, pandas as pd
    z0 = np.load(a.ref_npz, allow_pickle=False)
    peps = [str(x) for x in z0["peptides"]]
    ref = [str(x) for x in z0["alleles"]]
    aidx = {x: i for i, x in enumerate(ref)}
    d = pd.read_csv(a.data, keep_default_na=False, na_values=[""])
    d["is_hla"] = d.is_hla.astype(str).eq("True")
    d = d[d.is_hla]
    prior = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(ref).fillna(0).values
    logprior = np.log(prior + 1.0)
    ks = d[(d.label == 1) & d.split.isin(["val", "test"])]
    ka = ks.groupby("pep").mhc.apply(lambda s: sorted(set(aidx[x] for x in s if x in aidx)))
    known = [ka[p] for p in peps]
    multi = np.array([len(k) >= 2 for k in known])
    w_true = float(multi.mean())
    n = len(peps)

    def per_pep(S):
        order = np.argsort(-S, axis=1, kind="stable")
        rank_of = np.empty_like(order)
        rows = np.arange(S.shape[0])[:, None]
        rank_of[rows, order] = np.arange(S.shape[1])[None, :]
        best = np.array([rank_of[i, k].min() for i, k in enumerate(known)])
        return {"mrr": 1.0 / (best + 1), "hit1": (best < 1).astype(float), "hit5": (best < 5).astype(float)}

    rk = []
    for t in a.rank_tags:
        zz = np.load(os.path.join(a.outdir, f"testall_{t}.npz"), allow_pickle=False)
        if [str(x) for x in zz["peptides"]] != peps or [str(x) for x in zz["alleles"]] != ref:
            sys.exit(f"{t}: peptides or alleles differ from the reference file")
        rk.append({k: zz[k].astype(float) for k in ["mrr", "hit1", "hit5"]})
    rank = {k: np.mean([r[k] for r in rk], axis=0) for k in ["mrr", "hit1", "hit5"]}

    ws = sorted(set([0.0, 0.5, a.w]))
    pw = {w: [] for w in ws}
    for t in a.tags:
        z = np.load(os.path.join(a.outdir, f"testscores_{t}.npz"), allow_pickle=False)
        if [str(x) for x in z["peptides"]] != peps or [str(x) for x in z["alleles"]] != ref:
            sys.exit(f"{t}: peptides or alleles differ from the reference file")
        S = z["S"].astype(np.float64)
        for w in ws:
            pw[w].append(per_pep(S + w * logprior[None, :]))
    pwm = {w: {k: np.mean([r[k] for r in pw[w]], axis=0) for k in ["mrr", "hit1", "hit5"]} for w in ws}

    wt = np.where(multi, w_true / max(multi.sum(), 1), (1 - w_true) / max((~multi).sum(), 1))
    tp = d[(d.split == "test") & (d.label == 1)].groupby("pep").prot.agg(lambda s: s.value_counts().index[0])
    cid = pd.factorize(pd.Series(peps).map(tp))[0]
    if (cid < 0).any():
        sys.exit("some test peptides have no source protein")
    G = int(cid.max()) + 1
    CIDX = np.random.default_rng(a.seed).integers(0, G, size=(a.boot, G))

    def ci(x):
        sv = np.bincount(cid, weights=wt * x, minlength=G)
        sw = np.bincount(cid, weights=wt, minlength=G)
        bs = sv[CIDX].sum(axis=1) / sw[CIDX].sum(axis=1)
        return float((wt * x).sum() / wt.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    def fmt(x, signed=False):
        m, lo, hi = ci(x)
        return f"{m:+.4f} ({lo:+.4f} to {hi:+.4f})" if signed else f"{m:.4f} ({lo:.4f}-{hi:.4f})"

    print(f"{n} test peptides ({int(multi.sum())} multi-allele; share {w_true:.3f}); {G} source proteins; "
          f"intervals resample source proteins ({a.boot}) and exclude seed variance; prior weight fixed at {a.w}\n")
    print("weighted MRR, mean of three seeds")
    print("   pair-wise alone           ", fmt(pwm[0.0]["mrr"]))
    print("   pair-wise + prior, w=0.5  ", fmt(pwm[0.5]["mrr"]))
    print(f"   pair-wise + prior, w={a.w}  ", fmt(pwm[a.w]["mrr"]), "  <- validation-tuned weight")
    print("   AlleleRank                ", fmt(rank["mrr"]))
    print("weighted top-1 / top-5")
    for name, v in [("pair-wise + prior, w=%s" % a.w, pwm[a.w]), ("AlleleRank", rank)]:
        print(f"   {name:26s} top-1 {fmt(v['hit1'])}   top-5 {fmt(v['hit5'])}")
    print("\npaired differences in weighted MRR (AlleleRank minus ...)")
    print("   pair-wise + prior, w=0.5  :", fmt(rank["mrr"] - pwm[0.5]["mrr"], True))
    print(f"   pair-wise + prior, w={a.w}  :", fmt(rank["mrr"] - pwm[a.w]["mrr"], True), "  <- rule (iv) against the tuned baseline")
    print("   pair-wise alone           :", fmt(rank["mrr"] - pwm[0.0]["mrr"], True))
    print("\nper pair-wise seed, w =", a.w, "(AlleleRank three-seed mean minus that seed)")
    for t, r in zip(a.tags, pw[a.w]):
        print(f"   {t}: pair-wise + prior {fmt(r['mrr'])}   difference {fmt(rank['mrr'] - r['mrr'], True)}")
    print("\nper AlleleRank seed (that seed minus the pair-wise three-seed mean, w =", a.w, ")")
    for t, r in zip(a.rank_tags, rk):
        print(f"   {t}: {fmt(r['mrr'])}   difference {fmt(r['mrr'] - pwm[a.w]['mrr'], True)}")
    print("\nThe weight was fixed from validation peptides; no test score was used to choose it. Every value is a lower bound.")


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
    out = os.path.join(a.outdir, PRE + "testscores_" + t + ".npz")
    if os.path.exists(out):
        print("skip", t, "(already scored:", out + ")", flush=True)
        continue
    print("SCORE", t, flush=True)
    cmd = [sys.executable, os.path.abspath(__file__), "score", "--outdir", a.outdir, "--ref_npz", a.ref_npz,
           "--data", a.data, "--limit", str(a.limit), "--one", t]
    subprocess.run(cmd, check=True)
print("done; analysis: python scripts/score_test_pair.py analyze --tags", *a.tags)
