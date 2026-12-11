"""Follow-up to s4_cls_trace.py for the rows it could not match: prints the raw best-validation records of the
random-initialisation and Ankh-frozen runs, and lists the rank-loss MCNN runs in results/cmp and results/final that
are candidates for the '8M ranking' row of Supplementary Table S4.
"""
import csv, glob
files = sorted(glob.glob("results/plm/results_mcnn_all.csv*") + glob.glob("results/cmp/results_mcnn_all.csv")
               + glob.glob("results/final/results_mcnn_all.csv"))
want = ("r8_rank_esmrand", "fzank_rank")
cols = ("tag","row_type","epoch","split","sensitivity","specificity","accuracy","mcc","auc","mrr")
print("TABLE S4 targets: random init sens .7585 spec .7811 acc .7783 mcc .3879 auc .8514 | Ankh sens .6448 spec .5563 acc .5669 mcc .1303 auc .6116\n")
for f in files:
    for r in csv.DictReader(open(f, errors="ignore")):
        if r["tag"].startswith(want):
            print(f.split("/")[-1][-22:], [r.get(c, "")[:7] for c in cols])
print("\nrank-loss tags with MCNN in cmp/final (candidates for the 8M ranking row):")
seen = set()
for f in files:
    for r in csv.DictReader(open(f, errors="ignore")):
        t = r["tag"]
        if ("rank" in t or r.get("loss") == "rank") and r.get("esm_random") in ("", "0", "False", None) and r.get("freeze_lm") in ("", "0", "False", None) and "nomcnn" not in t and "e35" not in t and r["row_type"] == "best_val":
            k = (f, t)
            if k not in seen: seen.add(k); print(" ", f.split("/")[-2], t, "mcnn=", r.get("mcnn"), "esm=", r.get("esm"), "epochs=", r.get("epochs"), "max_train=", r.get("max_train"), "mcc=", r.get("mcc","")[:6])
