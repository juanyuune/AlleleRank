#!/usr/bin/env python3
"""Sequential hyperparameter search for the PLM + flank + MCNN model (train_mcnn.py), run one stage at a time.

  stage 1: single windows 2,4,6,8,10
  stage 2: multi-window sets = best k single windows (k = 2..5), plus the best single window for reference
  stage 3: filters 1024,512,256,128,64,32 with the best window set
  stage 4: hidden size 1500,1000,500 with the best window set and filters
Selection criterion: validation AUC (pooled). The test split is never scored here.
Finished runs are skipped on restart (results/search/run_<tag>.json exists). Results are written to results/search/."""
import argparse, json, os, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--stage", type=int, required=True, choices=[1, 2, 3, 4])
ap.add_argument("--outdir", default="results/search")
ap.add_argument("--filters0", type=int, default=256, help="filters used in stages 1-2")
ap.add_argument("--hidden0", type=int, default=500, help="hidden size used in stages 1-3")
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--max_train", type=int, default=500000)
ap.add_argument("--max_eval", type=int, default=100000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--esm", default="esm2_t6_8M_UR50D")
ap.add_argument("--tiny", type=int, default=0)
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--seqs", default="munis_code/seqs.py")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--cv", type=int, default=0, help="K > 1: evaluate every config by protein-grouped K-fold cross-validation (fold means are used for selection)")
ap.add_argument("--loss", default="bce", choices=["bce", "rank", "both"])
ap.add_argument("--amp", type=int, default=0)
args = ap.parse_args()
os.makedirs(args.outdir, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))


def load(tag):
    if args.cv > 1:  # cross-validation: aggregate the fold runs <tag>_f0 .. <tag>_f{K-1}
        runs = []
        for i in range(args.cv):
            p = f"{args.outdir}/run_{tag}_f{i}.json"
            if not os.path.exists(p): return None
            runs.append(json.load(open(p)))
        val = {k: sum(r["val"][k] for r in runs) / len(runs) for k in runs[0]["val"]
               if isinstance(runs[0]["val"][k], (int, float)) and all(isinstance(r["val"].get(k), (int, float)) for r in runs)}
        sd = {k: (sum((r["val"][k] - val[k]) ** 2 for r in runs) / (len(runs) - 1)) ** 0.5 for k in val}
        return {"args": runs[0]["args"], "val": val, "val_sd": sd, "minutes": sum(r["minutes"] for r in runs)}
    p = f"{args.outdir}/run_{tag}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def best_of(tags):
    rows = [(t, load(t)) for t in tags]
    rows = [(t, r) for t, r in rows if r]
    return max(rows, key=lambda x: x[1]["val"]["auc"]) if rows else (None, None)


def run(tag, windows, filters, hidden):
    if load(tag):
        print(f"skip {tag} (done)", flush=True); return
    mode = ["--mode", "cross", "--n_folds", str(args.cv)] if args.cv > 1 else ["--mode", "independent"]
    cmd = [sys.executable, f"{here}/train_mcnn.py", *mode, "--loss", args.loss, "--amp", str(args.amp), "--tag", tag, "--outdir", args.outdir,
           "--windows", *map(str, windows), "--filters", str(filters), "--hidden", str(hidden),
           "--epochs", str(args.epochs), "--max_train", str(args.max_train), "--max_eval", str(args.max_eval),
           "--seed", str(args.seed), "--esm", args.esm, "--tiny", str(args.tiny), "--data", args.data,
           "--seqs", args.seqs, "--workers", str(args.workers), "--eval_test", "0"]
    print("RUN", tag, windows, filters, hidden, flush=True)
    subprocess.run(cmd, check=True)


def table(configs):
    print("\n%-22s %-16s %7s %6s %7s %7s %7s %7s %7s %7s %7s %6s" % (
        "tag", "windows", "filters", "hidden", "AUC", "Sens", "Spec", "Acc", "MCC", "MRR", "MRR+pr", "min"))
    rows = []
    for tag, w, f, h in configs:
        r = load(tag)
        if r: rows.append((r["val"]["auc"], tag, w, f, h, r))
    rows = sorted(rows, key=lambda x: -x[0])
    for auc, tag, w, f, h, r in rows:
        v = r["val"]
        print("%-22s %-16s %7d %6d %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f %6.1f" % (
            tag, ",".join(map(str, w)), f, h, auc, v["sensitivity"], v["specificity"], v["accuracy"], v["mcc"],
            v.get("mrr", float("nan")), v.get("mrr_prior", float("nan")), r["minutes"]))
        if "val_sd" in r: print("%-22s %-16s %7s %6s %7.4f   (SD over folds)" % ("", "", "", "", r["val_sd"]["auc"]))
    return rows


S1 = [2, 4, 6, 8, 10]
if args.stage == 1:
    cfg = [(f"s1_w{w}", [w], args.filters0, args.hidden0) for w in S1]
elif args.stage == 2:
    s1 = [(w, load(f"s1_w{w}")) for w in S1]
    if not all(r for _, r in s1): sys.exit("stage 1 is not finished")
    order = [w for w, r in sorted(s1, key=lambda x: -x[1]["val"]["auc"])]
    print("single-window order (best first):", order)
    cfg = [("s1_w%d" % order[0], [order[0]], args.filters0, args.hidden0)]
    cfg += [("s2_top%d_%s" % (k, "-".join(map(str, order[:k]))), order[:k], args.filters0, args.hidden0) for k in range(2, 6)]
else:
    import re
    tags_prev = sorted({re.sub(r"_f\d$", "", f.replace("run_", "").replace(".json", "")) if args.cv > 1 else f.replace("run_", "").replace(".json", "")
                        for f in os.listdir(args.outdir) if f.startswith("run_")})
    if args.stage == 3:
        s2 = [t for t in tags_prev if t.startswith("s2_") or t.startswith("s1_")]
        t, r = best_of(s2)
        if not r: sys.exit("stage 2 is not finished")
        w = r["args"]["windows"]
        print("best window set from stages 1-2:", w, "val AUC", r["val"]["auc"])
        cfg = [("s3_f%d" % f, w, f, args.hidden0) for f in [1024, 512, 256, 128, 64, 32]]
    else:
        t, r = best_of([t for t in tags_prev if t.startswith("s3_")])
        if not r: sys.exit("stage 3 is not finished")
        w, f = r["args"]["windows"], r["args"]["filters"]
        print("best window set and filters from stage 3:", w, f, "val AUC", r["val"]["auc"])
        cfg = [("s4_h%d" % h, w, f, h) for h in [1500, 1000, 500]]

for tag, w, f, h in cfg:
    run(tag, w, f, h)
rows = table(cfg)
if rows:
    auc, tag, w, f, h, r = rows[0]
    json.dump({"stage": args.stage, "best_tag": tag, "windows": w, "filters": f, "hidden": h, "val_auc": auc},
              open(f"{args.outdir}/stage{args.stage}_best.json", "w"), indent=1)
    print(f"\nbest of stage {args.stage}: {tag}  val AUC {auc:.4f}")