"""Readable summary of every hyperparameter configuration that was run.

  python scripts/report.py --outdir results/search

Reads <outdir>/results_mcnn_all.csv (written by train_mcnn.py) and, if present, <outdir>/rescore_rank.csv (from rescore.py).
Writes into <outdir>:
  parameter_report.csv   one row per configuration (fold means), parameters first, then metrics
  parameter_report.xlsx  same, plus a per-fold sheet and one sheet per stage (if openpyxl is installed)
  parameter_report.md    plain text version to paste into notes
The best configuration of each stage by mean validation AUC is marked with BEST.
"""
import argparse, os, re
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--outdir", default="results/search")
a = ap.parse_args()
main = os.path.join(a.outdir, "results_mcnn_all.csv")
d = pd.read_csv(main, dtype={"windows": str})
b = d[d.row_type == "best_val"].copy()
if b.empty:
    raise SystemExit("no finished runs yet")
b["config"] = b.tag.str.replace(r"_f\d+$", "", regex=True)
b["fold"] = b.tag.str.extract(r"_f(\d+)$")[0]

STAGE = {"s1": ("1", "single window size"), "s2": ("2", "multi-window set"), "s3": ("3", "filter size"),
         "s4": ("4", "hidden layer size")}


def stage_of(cfg):
    k = cfg.split("_")[0]
    return STAGE.get(k, ("other", "other"))


PARAMS = ["windows", "filters", "hidden", "esm", "mcnn", "use_flanks", "region", "dropout", "loss", "epochs", "max_train",
          "max_eval", "batch_size", "lr", "lr_lm", "amp", "seed", "mode", "n_folds"]
PARAMS = [p for p in PARAMS if p in b]
METR = ["auc", "sensitivity", "specificity", "accuracy", "mcc", "ap", "auc_allele_mean", "mrr", "hit1", "hit5", "mrr_prior",
        "hit1_prior", "hit5_prior"]
METR = [m for m in METR if m in b]

g = b.groupby("config", sort=False)
mean = g[METR].mean()
sd = g[["auc", "mrr"]].std(ddof=1).add_suffix("_sd") if len(b) else None
rep = g[PARAMS].first().join(mean).join(sd).join(g.size().rename("folds")).join(g.minutes.sum().rename("minutes_total"))
rep.insert(0, "what_is_tested", [stage_of(c)[1] for c in rep.index])
rep.insert(0, "stage", [stage_of(c)[0] for c in rep.index])
rep["BEST"] = ""
for st, grp in rep.groupby("stage"):
    if st != "other":
        rep.loc[grp.auc.idxmax(), "BEST"] = "BEST (AUC)"

rs = os.path.join(a.outdir, "rescore_rank.csv")
if os.path.exists(rs):
    r = pd.read_csv(rs).sort_values("rank_n").drop_duplicates("tag", keep="last")
    rg = r.groupby("config")
    big = rg[["mrr", "hit1", "hit5", "mrr_prior", "hit1_prior"]].mean().add_prefix("big_")
    big["big_rank_peptides"] = rg.rank_peptides.mean()
    rep = rep.join(big)
rep = rep.reset_index().rename(columns={"config": "config_name"})
rep = rep.sort_values(["stage", "auc"], ascending=[True, False])

csv_path = os.path.join(a.outdir, "parameter_report.csv")
rep.round(5).to_csv(csv_path, index=False)

with open(os.path.join(a.outdir, "parameter_report.md"), "w") as f:
    for st, grp in rep.groupby("stage"):
        f.write(f"\n## Stage {st}: {grp.what_is_tested.iloc[0]}\n\n")
        cols = ["config_name", "windows", "filters", "hidden", "auc", "auc_sd", "sensitivity", "specificity", "accuracy", "mcc",
                "mrr", "hit1", "folds", "BEST"]
        cols = [c for c in cols if c in grp]
        try:
            f.write(grp[cols].round(4).to_markdown(index=False))
        except ImportError:
            f.write(grp[cols].round(4).to_string(index=False))
        f.write("\n")
try:
    with pd.ExcelWriter(os.path.join(a.outdir, "parameter_report.xlsx")) as xw:
        rep.round(5).to_excel(xw, sheet_name="all configurations", index=False)
        for st, grp in rep.groupby("stage"):
            grp.round(5).to_excel(xw, sheet_name=f"stage {st}"[:31], index=False)
        b[["tag", "config", "fold"] + PARAMS + METR + ["minutes"]].round(5).to_excel(xw, sheet_name="per fold", index=False)
    print("wrote parameter_report.xlsx")
except Exception as e:  # no openpyxl: the CSV and the markdown file are still written
    print("xlsx not written (", e, ") - use parameter_report.csv")
print("wrote", csv_path, "and parameter_report.md")
show = ["stage", "config_name", "windows", "filters", "hidden", "auc", "auc_sd", "sensitivity", "specificity", "accuracy", "mcc", "mrr", "folds", "BEST"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(rep[[c for c in show if c in rep]].round(4).to_string(index=False))