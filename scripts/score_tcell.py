"""Score the IEDB T-cell test table with a finished model (weights saved by train_mcnn.py).

Rules: Methods 2.2 (T-cell test rules, fixed 25 Nov 2026). Run it ONCE per frozen model, after the loss, PLM and other
choices are fixed. Do not run it while a training job is using the GPU.

  python scripts/score_tcell.py --selftest                                   # checks the metric code, no GPU, no data
  python scripts/score_tcell.py --outdir results/search --tag s4_h500_f0 --limit 40 --alpha_n 100   # smoke test only; do not report
  python scripts/score_tcell.py --outdir results/final --tag alleleRank_final
  python scripts/score_tcell.py --outdir results/final --tag alleleRank_noflank_final   # the no-flank model

Like rank_eval.py, this file executes train_mcnn.py up to the ranking-loss marker, so the model, data split and saved
weights are exactly those of the run. Settings are read from the run's best_val row in <outdir>/results_mcnn_all.csv.

What it does
  * candidates: all HLA alleles that occur in the MUNIS data (156); known alleles = the table's alleles;
  * flanks are EMPTY for every T-cell peptide (the IEDB export has no flanking sequence);
  * the prior is log(1 + training positives) as in rank_eval.py; its weight alpha is tuned on MUNIS validation peptides
    (grid 0, 0.1, 0.25, 0.5, 1, 2; best mean MRR) and frozen before the T-cell peptides are scored;
  * metrics per peptide: MRR of the best-ranked known allele, top-1, top-5, top-10, recall@5;
  * methods: model, model + prior, prior alone, random;
  * 95% bootstrap intervals over peptides and paired differences; the whole table and the strict-evidence subset.
Results: <out>/tcell_<tag>.json, <out>/tcell_<tag>_pp.npz, and a printed summary.
"""
import argparse, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--tag", default="alleleRank_final")
ap.add_argument("--peptides", default="derived/tcell_test_peptides.csv")
ap.add_argument("--out", default="results/tcell")
ap.add_argument("--alpha_n", type=int, default=1000, help="MUNIS validation peptides used to tune the prior weight")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--chunk", type=int, default=500, help="peptides scored per chunk")
ap.add_argument("--limit", type=int, default=0, help="smoke test: score only this many random T-cell peptides; output files get a smoke_ prefix; do NOT report these numbers")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--one", action="store_true", help="internal")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train_mcnn.py")
MAIN_CSV = os.path.join(a.outdir, "results_mcnn_all.csv")

# ---------------------------------------------------------------------------------------------------------------
# pure functions (numpy/pandas only); also run by --selftest
CORE = r'''
import numpy as _np, pandas as _pd, re as _re

_ALLELE = _re.compile(r"HLA-([A-G])\*?\s*(\d{2,3})\s*:?\s*(\d{2,3})")

def tc_norm(x):
    x = str(x).strip(); m = _ALLELE.search(x)
    return f"HLA-{m.group(1)}{m.group(2)}{m.group(3)}" if m else x.upper().replace("*", "").replace(":", "").replace(" ", "")

def tc_per_peptide(S, known):
    """S: peptides x alleles scores (higher = better); known: list of non-empty lists of allele column indices."""
    order = _np.argsort(-S, axis=1, kind="stable")
    rank_of = _np.empty_like(order); rows = _np.arange(S.shape[0])[:, None]
    rank_of[rows, order] = _np.arange(S.shape[1])[None, :]
    best = _np.array([rank_of[i, k].min() for i, k in enumerate(known)])
    return {"mrr": 1.0 / (best + 1), "top1": (best < 1).astype(float), "top5": (best < 5).astype(float),
            "top10": (best < 10).astype(float),
            "recall5": _np.array([_np.mean(rank_of[i, k] < 5) for i, k in enumerate(known)])}

def tc_ci(v, boot, rng):
    v = _np.asarray(v, float)
    idx = rng.integers(0, len(v), size=(boot, len(v)))
    bs = v[idx].mean(axis=1)
    return float(v.mean()), float(_np.percentile(bs, 2.5)), float(_np.percentile(bs, 97.5))

def tc_summarize(pp, boot, seed=0):
    """pp: {method: {metric: per-peptide array}}. Returns nested dict with mean and 95% CI, plus paired differences."""
    rng = _np.random.default_rng(seed)
    n = len(next(iter(next(iter(pp.values())).values())))
    idx = rng.integers(0, n, size=(boot, n))           # one set of resamples for all methods: differences stay paired
    out = {"n_peptides": int(n), "methods": {}, "diff": {}}
    for m, d in pp.items():
        out["methods"][m] = {k: {"mean": float(v.mean()), "lo": float(_np.percentile(v[idx].mean(1), 2.5)),
                                 "hi": float(_np.percentile(v[idx].mean(1), 97.5))} for k, v in d.items()}
    pairs = [("model", "prior"), ("model+prior", "prior"), ("model", "model+prior")]
    for x, y in pairs:
        if x in pp and y in pp:
            out["diff"][f"{x} - {y}"] = {}
            for k in pp[x]:
                z = pp[x][k] - pp[y][k]
                bs = z[idx].mean(1)
                out["diff"][f"{x} - {y}"][k] = {"mean": float(z.mean()), "lo": float(_np.percentile(bs, 2.5)),
                                                "hi": float(_np.percentile(bs, 97.5))}
    return out

def tc_fmt(name, s):
    L = [f"{name}  (peptides {s['n_peptides']})"]
    for m, d in s["methods"].items():
        L.append(f"  {m:12s} " + "  ".join(f"{k}={d[k]['mean']:.3f} [{d[k]['lo']:.3f},{d[k]['hi']:.3f}]"
                                           for k in ("top1", "top5", "top10", "recall5", "mrr")))
    for k, d in s["diff"].items():
        L.append(f"  diff {k:22s} " + "  ".join(f"{m}={d[m]['mean']:+.3f} [{d[m]['lo']:+.3f},{d[m]['hi']:+.3f}]"
                                                  for m in ("top1", "top5", "mrr")))
    return "\n".join(L)
'''

if a.selftest:
    import numpy as np
    exec(CORE)
    rng = np.random.default_rng(1)
    n, A = 400, 20
    known = [list(rng.choice(A, size=rng.integers(1, 4), replace=False)) for _ in range(n)]
    S = rng.normal(size=(n, A))
    for i, k in enumerate(known):
        S[i, k[0]] += 2.0                                  # planted signal
    pr = rng.normal(size=A)
    pp = {"model": tc_per_peptide(S, known), "model+prior": tc_per_peptide(S + 0.3 * pr, known),
          "prior": tc_per_peptide(np.tile(pr, (n, 1)), known), "random": tc_per_peptide(rng.normal(size=(n, A)), known)}
    # exact check on a tiny case
    T = np.array([[0.1, 0.9, 0.5], [0.9, 0.1, 0.5]]); kk = [[1], [1, 2]]
    r = tc_per_peptide(T, kk)
    assert r["top1"].tolist() == [1.0, 0.0] and np.allclose(r["mrr"], [1.0, 0.5]) and r["recall5"].tolist() == [1.0, 1.0]
    assert tc_norm("HLA-A*02:01") == tc_norm("HLA-A02:01") == tc_norm("HLA-A0201") == "HLA-A0201"
    s = tc_summarize(pp, 300)
    assert s["methods"]["model"]["mrr"]["mean"] > s["methods"]["random"]["mrr"]["mean"]
    assert s["methods"]["model"]["mrr"]["lo"] <= s["methods"]["model"]["mrr"]["mean"] <= s["methods"]["model"]["mrr"]["hi"]
    print(tc_fmt("selftest", s)); print("selftest OK")
    sys.exit(0)

# ---------------------------------------------------------------------------------------------------------------
# code that runs inside the namespace of train_mcnn.py (needs net, predict, tr, va, te, args, dev, np, pd, torch, os)
TAIL = r'''
import json as _json, time as _t
net.load_state_dict(torch.load(os.path.join(args.outdir, "model_" + args.tag + ".pt"), map_location=dev))
_t0 = _t.time()
_parts = [x for x in (tr, va, te) if x is not None]
_alleles = sorted({str(x) for p in _parts for x in p.mhc.unique() if str(x).startswith("HLA")})
_col = {x: j for j, x in enumerate(_alleles)}
_norm2col = {tc_norm(x): j for x, j in _col.items()}
print("candidate HLA alleles:", len(_alleles), flush=True)
_cnt = tr[tr.label == 1].mhc.value_counts()
_prior = np.array([np.log1p(_cnt.get(x, 0)) for x in _alleles])

def _tc_scores(peps):
    """logit matrix (len(peps) x alleles); the flanks are empty for every peptide."""
    out = []
    for s in range(0, len(peps), __CHUNK__):
        p = np.asarray(peps[s:s + __CHUNK__])
        grid = pd.DataFrame({"mhc": np.tile(_alleles, len(p)), "pep": np.repeat(p, len(_alleles))})
        grid["left"] = ""; grid["right"] = ""; grid["label"] = 0
        pr = predict(grid).reshape(len(p), len(_alleles))
        out.append(np.log(np.clip(pr, 1e-7, 1 - 1e-7) / np.clip(1 - pr, 1e-7, 1)))
        print(f"  scored {min(s + __CHUNK__, len(peps))}/{len(peps)} peptides, {(_t.time() - _t0) / 60:.1f} min", flush=True)
    return np.vstack(out)

# 1) prior weight tuned on MUNIS validation peptides (never on T-cell data)
_vp = va[(va.label == 1) & va.mhc.astype(str).str.startswith("HLA")]
if te is not None:
    _vp = _vp[~_vp.pep.isin(set(te.pep))]
_peps = _vp.pep.drop_duplicates()
_peps = _peps.sample(n=min(__ALPHA_N__, len(_peps)), random_state=0).values
_truth = _vp[_vp.pep.isin(set(_peps))].groupby("pep").mhc.apply(set)
_kn = [[_col[x] for x in _truth[p] if x in _col] for p in _peps]
_ok = [i for i, k in enumerate(_kn) if k]
Sv = _tc_scores(_peps[_ok]); _kn = [_kn[i] for i in _ok]
_grid = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
_vm = {g: float(tc_per_peptide(Sv + g * _prior[None, :], _kn)["mrr"].mean()) for g in _grid}
_alpha = max(_vm, key=_vm.get)
print("MUNIS validation MRR by prior weight:", {k: round(v, 3) for k, v in _vm.items()}, "-> alpha =", _alpha, flush=True)

# 2) T-cell peptides
_tab = pd.read_csv("__PEPTIDES__", keep_default_na=False)
if __LIMIT__:
    _tab = _tab.sample(n=min(__LIMIT__, len(_tab)), random_state=0).reset_index(drop=True)
_pre = "smoke_" if __LIMIT__ else ""
_known_all, _known_strict, _keep_all, _keep_strict = [], [], [], []
for i, r in enumerate(_tab.itertuples(index=False)):
    ks = [_norm2col[x] for x in str(r.alleles).split("|") if x in _norm2col]
    st = [_norm2col[x] for x in str(r.strict_alleles).split("|") if x and x in _norm2col]
    assert len(ks) == int(r.n_alleles), f"allele name mismatch for {r.pep}: {r.alleles}"
    _known_all.append(ks)
    _known_strict.append(st)
S = _tc_scores(_tab.pep.values)
_ties = float(np.mean([(S[i] == S[i].max()).sum() > 1 for i in range(len(S))]))
print(f"share of peptides whose top score is tied: {_ties:.4f}", flush=True)
_rng = np.random.default_rng(0)
_methods = {"model": S, "model+prior": S + _alpha * _prior[None, :], "prior": np.tile(_prior, (len(S), 1)),
            "random": _rng.random(S.shape)}
_res = {"tag": args.tag, "alpha": _alpha, "val_mrr_by_alpha": _vm, "n_alleles": len(_alleles), "flanks": "empty",
        "top_tied_share": _ties, "use_flanks": int(args.use_flanks), "subsets": {}}
_pp_save = {}
for _name, _known in (("all", _known_all), ("strict", _known_strict)):
    _idx = np.array([i for i, k in enumerate(_known) if k])
    _kn = [_known[i] for i in _idx]
    _pp = {m: tc_per_peptide(M[_idx], _kn) for m, M in _methods.items()}
    _sm = tc_summarize(_pp, __BOOT__)
    _sm["multi_share"] = float(np.mean([len(k) >= 2 for k in _kn]))
    _res["subsets"][_name] = _sm
    print(tc_fmt(_name + " (" + args.tag + ")", _sm) + f"\n  multi-allele share {_sm['multi_share']:.3f}", flush=True)
    for m, d in _pp.items():
        for k, v in d.items():
            _pp_save[f"{_name}/{m}/{k}"] = v
    _pp_save[f"{_name}/pep"] = _tab.pep.values[_idx].astype(str)
os.makedirs("__OUT__", exist_ok=True)
with open(os.path.join("__OUT__", _pre + "tcell_" + args.tag + ".json"), "w") as _f:
    _json.dump(_res, _f, indent=1)
np.savez_compressed(os.path.join("__OUT__", _pre + "tcell_" + args.tag + "_pp.npz"), **_pp_save)
print("written", os.path.join("__OUT__", _pre + "tcell_" + args.tag + ".json"), "minutes", round((_t.time() - _t0) / 60, 1), flush=True)
'''

def build_tail():
    return (TAIL.replace("__CHUNK__", str(a.chunk)).replace("__ALPHA_N__", str(a.alpha_n))
            .replace("__PEPTIDES__", a.peptides).replace("__BOOT__", str(a.boot)).replace("__OUT__", a.out).replace("__LIMIT__", str(a.limit)))

import pandas as pd
d = pd.read_csv(MAIN_CSV, dtype=str, keep_default_na=False)
row = d[(d.tag == a.tag) & (d.row_type == "best_val")]
if row.empty:
    sys.exit(f"no best_val row for {a.tag} in {MAIN_CSV}")
r = row.iloc[-1]
argv = ["train_mcnn.py", "--tag", a.tag, "--outdir", a.outdir]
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
print("scoring", a.tag, "with settings from", MAIN_CSV, flush=True)
exec(compile(head + "\n" + CORE + "\n" + build_tail(), "train_mcnn_tcell", "exec"),
     {"__name__": "__main__", "__file__": TRAIN})