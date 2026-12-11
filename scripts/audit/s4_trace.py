"""First, coarse pass at tracing Supplementary Table S4 values: searches results/ and logs/ for files that contain at
least three of the four printed values (sensitivity, specificity, accuracy, MCC) of a row. Superseded by s4_cls_trace.py.
"""
import re, os, glob
# (row, column) -> value printed in Supplementary Table S4
T = {
 "8M ranking":      dict(sens=.7792, spec=.8197, acc=.8149, mcc=.4480),
 "8M plain head":   dict(sens=.8018, spec=.8312, acc=.8278, mcc=.4763),
 "8M random init":  dict(sens=.7585, spec=.7811, acc=.7783, mcc=.3879),
 "35M ranking":     dict(sens=.7680, spec=.8031, acc=.7990, mcc=.4181),
 "8M frozen":       dict(sens=.6430, spec=.5916, acc=.5978, mcc=.1529),
 "35M frozen":      dict(sens=.5338, spec=.6311, acc=.6196, mcc=.1094),
 "Ankh frozen":     dict(sens=.6448, spec=.5563, acc=.5669, mcc=.1303),
}
flt = re.compile(r"-?\d+\.\d+(?:[eE]-?\d+)?")
hits = {}
files = [f for pat in ("results/**/*.json","results/**/*.csv","results/**/*.txt","logs/**/*.log","logs/**/*.txt")
         for f in glob.glob(pat, recursive=True) if os.path.getsize(f) < 50e6]
for f in files:
    try: txt = open(f, errors="ignore").read()
    except Exception: continue
    nums = {round(float(x), 4) for x in flt.findall(txt)}
    for row, d in T.items():
        got = [k for k, v in d.items() if v in nums]
        if len(got) >= 3: hits.setdefault(row, []).append((f, got))
for row in T:
    print(row, "->", hits.get(row, "NOT FOUND (no file holds 3 of 4 values)"))
