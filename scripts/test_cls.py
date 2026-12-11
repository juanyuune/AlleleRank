"""Score ONE finished run on the TEST split for the classification metrics, from its saved weights, when the run itself
was made with --eval_test 0. It reproduces exactly what train_mcnn.py does in its `if args.eval_test:` block:
    pt = predict(te); metrics(te, pt, thr=<threshold fixed on VALIDATION>)

Safety: before touching the test split it re-scores the validation split with the saved weights and compares every
numeric metric with the "val" entry of run_<tag>.json. If any differs by more than --tol, it stops and writes nothing.
(Predictions may differ slightly if mixed precision or GPU nondeterminism is involved; that is what --tol is for.)
It never changes results_mcnn_all.csv and never overwrites an existing output file.

  python scripts/test_cls.py --outdir results/final --tag full_rank_s0

Do not run while a training job is using the GPU. Result: <outdir>/test_cls_<tag>.json
"""
import argparse, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--tag", required=True)
ap.add_argument("--tol", type=float, default=1e-4)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "train_mcnn.py")
MAIN_CSV = os.path.join(a.outdir, "results_mcnn_all.csv")
OUT = os.path.join(a.outdir, f"test_cls_{a.tag}.json")
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists; the test split is scored once per model. Not overwriting.")

TAIL = r'''
import time as _t
_t0 = _t.time()
for _n in ("metrics", "predict", "te", "va", "net", "dev"):
    assert _n in globals(), "train_mcnn.py layout changed: " + _n + " is not defined before the ranking-loss marker"
net.load_state_dict(torch.load(os.path.join(args.outdir, "model_" + args.tag + ".pt"), map_location=dev))
_run = json.load(open(os.path.join(args.outdir, "run_" + args.tag + ".json")))
_saved = _run["val"]
_mv = metrics(va, predict(va))
_chk = {}
for _k, _v in _mv.items():
    if isinstance(_v, (int, float)) and isinstance(_saved.get(_k), (int, float)):
        _chk[_k] = (float(_v), float(_saved[_k]))
print("validation reproduction (new, saved):", {k: (round(x, 6), round(y, 6)) for k, (x, y) in _chk.items()}, flush=True)
_bad = [k for k, (x, y) in _chk.items() if abs(x - y) > __TOL__]
if not _chk or "threshold" not in _saved:
    print("NOT WRITTEN: nothing comparable or no saved threshold", flush=True)
elif _bad:
    print("NOT WRITTEN: validation not reproduced for", _bad, flush=True)
else:
    _res = metrics(te, predict(te), thr=_saved["threshold"])
    _res = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in _res.items()}
    with open(__OUT__, "w") as _f:
        json.dump({"tag": args.tag, "threshold_from_validation": float(_saved["threshold"]),
                   "validation_reproduced_within": __TOL__, "test": _res}, _f, indent=1, default=float)
    print("TEST", args.tag, _res, "written", __OUT__, "minutes", round((_t.time() - _t0) / 60, 1), flush=True)
'''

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
tail = TAIL.replace("__TOL__", repr(a.tol)).replace("__OUT__", repr(OUT))
exec(compile(head + "\n" + tail, "train_mcnn_testcls", "exec"), {"__name__": "__main__", "__file__": TRAIN})