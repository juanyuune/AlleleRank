#!/usr/bin/env python3
"""Summarise cross-validation runs from results_mcnn_all.csv: mean and SD over folds for every config.
Folds are runs whose tag ends in _f<number> (for example s1_w4_f0 ... s1_w4_f4) with row_type best_val.
Usage: python scripts/cv_summary.py [results/search/results_mcnn_all.csv]"""
import re, sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results/search/results_mcnn_all.csv"
d = pd.read_csv(path)
d = d[d.row_type == "best_val"].copy()
d = d[d.tag.str.contains(r"_f\d+$")]
d["config"] = d.tag.str.replace(r"_f\d+$", "", regex=True)
cols = [c for c in ["auc", "sensitivity", "specificity", "accuracy", "mcc", "mrr", "hit1", "hit5", "mrr_prior"] if c in d]
rows = []
for cfg, g in d.groupby("config"):
    r = {"config": cfg, "folds": len(g)}
    for c in cols:
        r[c] = f"{g[c].mean():.4f} +/- {g[c].std(ddof=1):.4f}" if len(g) > 1 else f"{g[c].mean():.4f}"
    rows.append(r)
out = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.to_string(index=False))
out.to_csv(path.replace(".csv", "_cv_summary.csv"), index=False)
print("saved", path.replace(".csv", "_cv_summary.csv"))