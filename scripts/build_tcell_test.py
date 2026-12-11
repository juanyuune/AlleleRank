#!/usr/bin/env python
"""Build the IEDB T-cell test table for AlleleRank (rules fixed 25 Nov 2026).

Rules (see Methods 2.2):
  * pair = positive if >=1 assay reports a positive response with an allele-level class I HLA restriction
  * negative assay rows are ignored (conflicting pairs therefore count as positive)
  * peptides of 8-15 residues, human host, linear peptide
  * peptides that occur in MUNIS (positives by default) are removed
  * only alleles among the ranked alleles are kept; peptides without a known ranked allele are dropped
  * strict flag: evidence code is "Single allele present" or one of the four "T cell assay" codes

CPU only. Reads 8 of the 161 columns of the IEDB export in chunks.

Usage (from the project root):
  python scripts/build_tcell_test.py \
      --tcell data/tcell_full_v3.csv \
      --munis derived/el_train_dedup_split.csv data/el_test.csv \
      --out_dir derived --report results/tcell_test_report.txt
Add --pep_col/--mhc_col/--label_col if the column names are not detected.
"""
import argparse, re, sys
from collections import defaultdict, Counter
import pandas as pd

TCELL_COLS = {0: "assay", 10: "otype", 11: "pep", 43: "host", 122: "qual",
              141: "mhc", 143: "evid", 145: "cls"}
STRICT = {"Single allele present",
          "T cell assay -Mismatched MHC molecules",
          "T cell assay -Biological process measured",
          "T cell assay -MHC subset identification",
          "T cell assay -T cell subset identification"}
AA = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{8,15}$")
ALLELE = re.compile(r"HLA-([A-G])\*?\s*(\d{2,3})\s*:?\s*(\d{2,3})")
ALLELE_TEST = r"HLA-[A-G]\*?\s*\d{2,3}\s*:?\s*\d{2,3}"

lines = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); lines.append(s)

def norm_allele(x):
    """HLA-A*02:01 / HLA-A0201 / HLA-A02:01 -> HLA-A0201; other names -> upper, no '*', ':' or spaces."""
    x = str(x).strip()
    m = ALLELE.search(x)
    if m:
        return f"HLA-{m.group(1)}{m.group(2)}{m.group(3)}"
    return x.upper().replace("*", "").replace(":", "").replace(" ", "")

def pick(cols, cands, given):
    if given:
        return given
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    return None

def is_pos(v):
    return str(v).strip().lower() in {"1", "1.0", "true", "pos", "positive"}

def read_munis(path, a):
    head = pd.read_csv(path, nrows=2)
    cols = list(head.columns)
    pc = pick(cols, ["pep", "peptide", "sequence"], a.pep_col)
    mc = pick(cols, ["mhc", "allele", "hla", "mhc_allele"], a.mhc_col)
    lc = pick(cols, ["label", "y", "is_positive", "positive", "target", "binder"], a.label_col)
    say(f"MUNIS file {path}: columns {cols}")
    say(f"  using pep={pc} mhc={mc} label={lc}")
    if pc is None:
        sys.exit("cannot find the peptide column; pass --pep_col")
    use = [c for c in (pc, mc, lc) if c is not None]
    df = pd.read_csv(path, usecols=use, dtype=str)
    if lc is not None:
        pos = df[df[lc].map(is_pos)]
    else:
        say("  no label column found: treating every row as positive")
        pos = df
    return df, pos, pc, mc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tcell", default="data/tcell_full_v3.csv")
    ap.add_argument("--munis", nargs="+", default=["derived/el_train_dedup_split.csv", "data/el_test.csv"])
    ap.add_argument("--munis_scope", choices=["pos", "all"], default="pos",
                    help="remove IEDB peptides found among MUNIS positives (pos) or among any MUNIS row (all)")
    ap.add_argument("--alleles", default=None, help="file with one ranked allele per line (default: HLA alleles in any MUNIS row)")
    ap.add_argument("--pep_col"); ap.add_argument("--mhc_col"); ap.add_argument("--label_col")
    ap.add_argument("--out_dir", default="derived")
    ap.add_argument("--report", default="results/tcell_test_report.txt")
    a = ap.parse_args()

    # ---- MUNIS peptides and ranked alleles
    remove_peps, munis_alleles = set(), set()
    for p in a.munis:
        df, pos, pc, mc = read_munis(p, a)
        src = df if a.munis_scope == "all" else pos
        remove_peps |= set(src[pc].dropna())
        if mc is not None:
            munis_alleles |= {norm_allele(x) for x in df[mc].dropna().unique()}
    if a.alleles:
        ranked = {norm_allele(x) for x in open(a.alleles).read().split() if x.strip()}
        say(f"ranked alleles read from {a.alleles}: {len(ranked)}")
    else:
        ranked = {x for x in munis_alleles if x.startswith("HLA-")}
        say(f"ranked alleles = HLA alleles in any MUNIS row: {len(ranked)} (the manuscript uses 156)")
        if len(ranked) != 156:
            say("  WARNING: not 156; check the allele list (--alleles) before scoring")
    say(f"MUNIS peptides used for removal ({a.munis_scope}): {len(remove_peps)}")

    # ---- IEDB T-cell export
    agg = defaultdict(lambda: [0, 0, set()])      # (pep, allele) -> [n assay rows, n strict rows, raw names]
    n_rows = n_keep = 0
    for ch in pd.read_csv(a.tcell, header=None, skiprows=2, usecols=list(TCELL_COLS),
                          chunksize=200000, low_memory=False, dtype=str):
        ch = ch.rename(columns=TCELL_COLS)
        n_rows += len(ch)
        ch = ch[(ch.otype == "Linear peptide")
                & ch.host.fillna("").str.contains("Homo sapiens")
                & ch.qual.fillna("").str.startswith("Positive")
                & ch.pep.fillna("").str.match(AA)
                & (ch.cls.fillna("").str.strip() == "I")
                & ch.mhc.fillna("").str.contains(ALLELE_TEST)]
        n_keep += len(ch)
        for pep, m, ev in zip(ch.pep, ch.mhc, ch.evid.fillna("")):
            k = (pep, norm_allele(m))
            r = agg[k]
            r[0] += 1
            r[1] += int(ev in STRICT)
            r[2].add(m)
    say(f"\nIEDB rows read {n_rows}; positive human class I allele-level rows kept {n_keep}")
    pairs = pd.DataFrame([(k[0], k[1], v[0], v[1], "|".join(sorted(v[2]))) for k, v in agg.items()],
                         columns=["pep", "allele", "n_rows", "n_strict_rows", "iedb_names"])
    pairs["strict"] = (pairs.n_strict_rows > 0).astype(int)
    say(f"step 0  unique pairs {len(pairs)}  unique peptides {pairs.pep.nunique()}")

    # ---- remove MUNIS peptides
    in_munis = pairs.pep.isin(remove_peps)
    say(f"step 1  peptides also in MUNIS removed: {pairs[in_munis].pep.nunique()} peptides, {int(in_munis.sum())} pairs")
    pairs = pairs[~in_munis]
    say(f"        remaining pairs {len(pairs)}  peptides {pairs.pep.nunique()}")

    # ---- restrict to ranked alleles
    out_set = pairs[~pairs.allele.isin(ranked)]
    say("step 2  alleles outside the ranked set (top 15 by pairs): "
        + str(Counter(out_set.allele).most_common(15)))
    pairs = pairs[pairs.allele.isin(ranked)].copy()
    say(f"        pairs on ranked alleles {len(pairs)}  peptides {pairs.pep.nunique()}  alleles used {pairs.allele.nunique()}")
    if len(pairs) == 0:
        sys.exit("no pairs left: allele names probably do not match; inspect the MUNIS allele names")

    # ---- peptide-level table
    g = pairs.groupby("pep")
    pep_tab = pd.DataFrame({
        "alleles": g.allele.apply(lambda s: "|".join(sorted(s))),
        "n_alleles": g.allele.nunique(),
        "strict_alleles": g[["allele", "strict"]].apply(lambda d: "|".join(sorted(d.allele[d.strict == 1]))),
    }).reset_index()
    pep_tab["n_strict"] = pep_tab.strict_alleles.map(lambda s: 0 if s == "" else s.count("|") + 1)
    say(f"\npeptides in the test table: {len(pep_tab)}")
    say("alleles per peptide: " + str(dict(sorted(Counter(pep_tab.n_alleles.clip(upper=5)).items()))) + "  (5 = 5 or more)")
    say(f"strict subset: {int((pep_tab.n_strict > 0).sum())} peptides, {int(pairs.strict.sum())} pairs")
    top = Counter(pairs.allele).most_common(10)
    say("top alleles by pairs: " + str(top))
    a201 = (pep_tab.alleles.str.contains("HLA-A0201")).mean()
    say(f"share of peptides with HLA-A0201 as a known allele: {a201:.3f}")
    pep_len = Counter(pep_tab.pep.str.len())
    say("peptide length counts: " + str(dict(sorted(pep_len.items()))))

    import os
    os.makedirs(a.out_dir, exist_ok=True)
    pairs.to_csv(f"{a.out_dir}/tcell_test_pairs.csv", index=False)
    pep_tab.to_csv(f"{a.out_dir}/tcell_test_peptides.csv", index=False)
    say(f"\nwritten: {a.out_dir}/tcell_test_pairs.csv, {a.out_dir}/tcell_test_peptides.csv")
    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    open(a.report, "w").write("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()