"""Trace the classification columns of Supplementary Table S4 (sensitivity, specificity, accuracy, MCC) to saved runs.
For each table row, looks for a pair of fold-0 and fold-1 best-validation records in results/{plm,cmp,final,loss}/
results_mcnn_all.csv* whose mean matches the printed values within 1.6e-4.
"""
import csv, glob, re, collections
S4 = {  # row: (sens, spec, acc, mcc, auc_mean)
 "8M pair-wise (start)": (.8884,.9377,.9319,.7279,.9682),
 "8M ranking":      (.7792,.8197,.8149,.4480,.8843),
 "8M plain head":   (.8018,.8312,.8278,.4763,.8937),
 "8M random init":  (.7585,.7811,.7783,.3879,.8514),
 "35M ranking":     (.7680,.8031,.7990,.4181,.8693),
 "8M frozen":       (.6430,.5916,.5978,.1529,.6638),
 "35M frozen":      (.5338,.6311,.6196,.1094,.6384),
 "Ankh frozen":     (.6448,.5563,.5669,.1303,.6116),
}
files = sorted(glob.glob("results/plm/results_mcnn_all.csv*") + glob.glob("results/cmp/results_mcnn_all.csv")
               + glob.glob("results/final/results_mcnn_all.csv") + glob.glob("results/loss/results_mcnn_all.csv*"))
rec = collections.defaultdict(list)          # tag -> [(file, time, metrics)]
for f in files:
    for r in csv.DictReader(open(f, errors="ignore")):
        if r.get("row_type") != "best_val": continue
        try: m = tuple(float(r[k]) for k in ("sensitivity","specificity","accuracy","mcc","auc"))
        except Exception: continue
        rec[r["tag"]].append((f, r.get("time",""), m))
# fold-0/1 means per tag stem, using every distinct file combination
stems = collections.defaultdict(dict)
for tag, lst in rec.items():
    mm = re.match(r"(.+)_f([01])$", tag)
    if mm: stems[mm.group(1)][int(mm.group(2))] = lst
print("tags with fold 0 and 1:", {s: sorted(d) for s, d in stems.items() if len(d) == 2})
print()
for row, tgt in S4.items():
    found = []
    for stem, d in stems.items():
        if len(d) < 2: continue
        for a in d[0]:
            for b in d[1]:
                mean = tuple((x+y)/2 for x, y in zip(a[2], b[2]))
                if all(abs(round(mean[i],4) - tgt[i]) < 1.6e-4 for i in range(4)):
                    found.append((stem, a[0], a[1], b[0], b[1]))
    print(row, "->", found if found else "NO fold-0/1 mean matches sens, spec, acc and MCC")
print("\ndistinct tags per file:")
for f in files:
    print(" ", f, sorted({t for t, l in rec.items() for x in l if x[0] == f})[:30])
