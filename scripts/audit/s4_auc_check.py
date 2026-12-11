"""Check the AUC mean and SD printed in Supplementary Table S4 against the best-validation rows of
results/*/results_mcnn_all.csv* (folds 0 and 1), and confirm that all file copies of a run agree.
"""
import csv, glob, statistics as st
T = {  # tag stem: (table AUC mean, table SD)
 "s4_h500": (.9682,.0013), "l_rank": (.8843,.0195), "nomcnn_rank": (.8937,.0160),
 "r8_rank_esmrand": (.8514,.0177), "e35_rank": (.8693,.0148),
 "fz8_rank": (.6638,.0081), "fz35_rank": (.6384,.0007), "fzank_rank": (.6116,.1180)}
files = sorted(glob.glob("results/*/results_mcnn_all.csv*"))
for stem, (m0, s0) in T.items():
    vals = {0: set(), 1: set()}
    for f in files:
        for r in csv.DictReader(open(f, errors="ignore")):
            if r["row_type"] == "best_val" and r["tag"] in (stem + "_f0", stem + "_f1"):
                vals[int(r["tag"][-1])].add(round(float(r["auc"]), 6))
    if not (vals[0] and vals[1]): print(stem, "missing fold"); continue
    ok = all(len(v) == 1 for v in vals.values())      # all file copies agree
    a, b = min(vals[0]), min(vals[1])
    print(f"{stem:16s} AUC mean {(a+b)/2:.4f} (table {m0:.4f}) SD {st.stdev([a,b]):.4f} (table {s0:.4f}) copies_agree={ok}")
