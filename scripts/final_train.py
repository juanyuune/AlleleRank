"""Build (and optionally run) the FINAL model in independent mode from the best settings found by cross-validation.

  python scripts/final_train.py --search_dir results/search --outdir results/final            # prints the command
  python scripts/final_train.py --search_dir results/search --outdir results/final --run      # runs it

It reads stage4_best.json (else stage3, stage2, stage1) for windows, filters and hidden size. Independent mode trains on the
train split, picks the epoch on the validation split, then scores the held-out TEST split ONCE with the validation threshold.
It saves, in --outdir:  PKL/<tag>_val.pkl and PKL/<tag>_test.pkl (fpr, tpr, thresholds, AUC for ROC curves),
model_<tag>.pt (weights of the best epoch), preds_<tag>.csv.gz, run_<tag>.json, and rows in results_mcnn_all.csv.
Run it only after the loss, PLM and all other choices are fixed: the test split must be used once.
"""
import argparse, json, os, shlex, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--search_dir", default="results/search")
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--tag", default="alleleRank_final")
ap.add_argument("--esm", default="esm2_t6_8M_UR50D", help="the PLM chosen by the PLM comparison")
ap.add_argument("--loss", default="bce", choices=["bce", "rank", "both"], help="the loss chosen by the loss comparison")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--patience", type=int, default=1)
ap.add_argument("--max_train", type=int, default=0, help="0 = all training rows")
ap.add_argument("--max_eval", type=int, default=0, help="0 = all validation and test rows")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rank_n", type=int, default=2000)
ap.add_argument("--run", action="store_true")
a = ap.parse_args()

best = None
for st in (4, 3, 2, 1):
    p = os.path.join(a.search_dir, f"stage{st}_best.json")
    if os.path.exists(p):
        best = json.load(open(p)); best["file"] = p; break
if not best:
    sys.exit(f"no stage*_best.json in {a.search_dir}: finish at least one search stage first")
print(f"settings from {best['file']}: windows {best['windows']}, filters {best['filters']}, hidden {best['hidden']} "
      f"(stage {best['stage']} best, config {best['best_tag']}, mean CV AUC {best['val_auc']:.4f})")
if best["stage"] < 4:
    print("WARNING: stage 4 is not finished, so these are not the final settings yet")

cmd = [sys.executable, "scripts/train_mcnn.py", "--mode", "independent", "--tag", a.tag, "--outdir", a.outdir,
       "--windows", *map(str, best["windows"]), "--filters", str(best["filters"]), "--hidden", str(best["hidden"]),
       "--esm", a.esm, "--loss", a.loss, "--epochs", str(a.epochs), "--patience", str(a.patience),
       "--max_train", str(a.max_train), "--max_eval", str(a.max_eval), "--seed", str(a.seed),
       "--rank_n", str(a.rank_n), "--eval_test", "1"]
line = "nohup " + " ".join(shlex.quote(c) for c in cmd) + f" > {a.outdir}/{a.tag}.log 2>&1 &"
print("\n" + line)
if a.run:
    os.makedirs(a.outdir, exist_ok=True)
    with open(f"{a.outdir}/{a.tag}.log", "w") as fh:
        subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"started; watch with: tail -f {a.outdir}/{a.tag}.log")