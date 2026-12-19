"""POST HOC, reviewer-driven checks on the MUNIS test set (CPU only; nothing is re-trained and no model is run).

Reads the saved test scores of the three final AlleleRank models (testall_<tag>.npz), of the three full-data pair-wise
models (testscores_<tag>.npz, written by score_test_pair.py) and of MHCflurry (testall_mhcflurry.npz).  Definitions are
those of scripts/post_hoc/_common.py: known alleles = positive HLA labels in val + test, weights = true multi-allele
share of the test set (rule i), 95% intervals from a bootstrap over source proteins (they omit seed variance), ties
between alleles broken by allele order (stable sort).  All values are lower bounds because a missing label is untested.
Every analysis here was added after the test split was scored: report it as post hoc.

Sections (--only picks some; default all):
  sanity     recompute per-peptide reciprocal ranks from the saved scores and compare them with the saved 'mrr' arrays
  table3     weighted MRR and top-k for every method incl. the pair-wise models and a random ranking; paired differences;
             per-seed values (the manuscript's +0.0039 against the tuned pair-wise control is re-derived as a check)
  overlap    the same comparison after removing test peptides that also occur in the validation split (718 expected; 1,821 is the count over all rows, not HLA positives)
  alleles    macro-averaged allele performance, by training-count quartile, by locus; per-allele CSV
  metrics    Hit@k, Recall@k, MAP, nDCG@10 and median best rank for every method
  offset     how much of each model's performance is a per-allele score offset (implicit prior): implied-prior ranking,
             centred scores, centred scores plus the explicit prior
  baselines  motif baselines trained on the training split only: positional naive Bayes (with and without prior, anchors only,
             length-conditioned prior) and a multinomial logistic regression on positional one-hot features.  The smoothing
             constant and the number of epochs are chosen on validation peptides (validation-split labels only).

  python scripts/post_hoc/post_reviewer_checks.py --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 \
      --pair_tags full_pair_s0 full_pair_s1 full_pair_s2 | tee results/final/post_reviewer_checks.txt
"""
import argparse, math, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import Test

SECTIONS = ["sanity", "table3", "overlap", "alleles", "metrics", "offset", "baselines"]
ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True, help="AlleleRank models (ranking loss, no flank encoder)")
ap.add_argument("--pair_tags", nargs="*", default=[], help="full-data pair-wise models scored by score_test_pair.py")
ap.add_argument("--w", type=float, default=1.0, help="prior weight tuned on validation peptides for the pair-wise models")
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--mhc", default="results/final/testall_mhcflurry.npz")
ap.add_argument("--only", nargs="*", default=None, choices=SECTIONS)
ap.add_argument("--min_test", type=int, default=10, help="alleles with fewer test peptides are left out of the macro averages")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--val_n", type=int, default=5000, help="validation peptides used to tune the baselines")
ap.add_argument("--epochs", type=int, default=12)
a = ap.parse_args()
todo = a.only or SECTIONS

T = Test(a.tags, a.outdir, a.data, a.seed, a.boot)
n, A = T.n, len(T.alleles)
d = T.d
aidx = {x: i for i, x in enumerate(T.alleles)}
K = np.zeros((n, A), bool)
for i, k in enumerate(T.known):
    K[i, k] = True
nk = K.sum(1)
KM = int(nk.max())
cnt = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(T.alleles).fillna(0).values
logprior = np.log(cnt + 1.0)
locus = np.array([x.split("-")[1][0] for x in T.alleles])
ALL = np.ones(n, bool)
print(f"{n} test peptides ({int(T.multi.sum())} multi-allele, true share {T.W:.3f}); {A} alleles; "
      f"{len(set(T.prot))} source proteins; boot {a.boot}; post hoc, CPU only\n")


def load_S(path):
    z = np.load(path, allow_pickle=False)
    if [str(x) for x in z["peptides"]] != T.peps or [str(x) for x in z["alleles"]] != T.alleles:
        sys.exit(f"{path}: peptides or alleles differ from the AlleleRank files")
    return z["S"].astype(np.float64)


# ---------------------------------------------------------------- metrics from a score matrix
def ranks(S):
    order = np.argsort(-S, axis=1, kind="stable")
    R = np.empty(order.shape, dtype=np.int32)
    R[np.arange(S.shape[0])[:, None], order] = np.arange(S.shape[1], dtype=np.int32)[None, :]
    return R


IDCG = np.concatenate([[1.0], np.cumsum([1.0 / math.log2(i + 2) for i in range(KM)])])
IDCG = np.array([IDCG[min(m, 10)] for m in range(KM + 1)])


def metr(S, R=None):
    R = ranks(S) if R is None else R
    Rk = np.sort(np.where(K, R, A), axis=1)[:, :KM]
    valid = Rk < A
    best = Rk[:, 0] + 1
    prec = np.arange(1, KM + 1)[None, :] / (Rk + 1.0)
    return {"mrr": 1.0 / best, "hit1": (best <= 1) * 1.0, "hit5": (best <= 5) * 1.0, "hit10": (best <= 10) * 1.0,
            "recall5": (Rk < 5).sum(1) / nk, "recall10": (Rk < 10).sum(1) / nk,
            "map": (prec * valid).sum(1) / nk, "ndcg10": ((Rk < 10) / np.log2(Rk + 2.0)).sum(1) / IDCG[nk],
            "best": best.astype(float)}


def avg_metr(S_list):
    ms = [metr(S) for S in S_list]
    return {k: np.mean([m[k] for m in ms], axis=0) for k in ms[0]}, ms


def random_metr():
    out = {k: np.full(n, np.nan) for k in ["mrr", "hit1", "hit5", "hit10", "recall5", "recall10", "map", "ndcg10", "best"]}
    for m in np.unique(nk):
        m = int(m)
        tot = math.comb(A, m)
        pmin = np.array([math.comb(A - 1 - r, m - 1) / tot if A - 1 - r >= m - 1 else 0.0 for r in range(A)])
        sel = nk == m
        out["mrr"][sel] = (pmin / np.arange(1, A + 1)).sum()
        for kk, key in [(1, "hit1"), (5, "hit5"), (10, "hit10")]:
            out[key][sel] = 1.0 - (math.comb(A - kk, m) / tot if A - kk >= m else 0.0)
        out["recall5"][sel] = 5.0 / A
        out["recall10"][sel] = 10.0 / A
    return out


# ---------------------------------------------------------------- the methods
METH = {}
rank_S = [load_S(os.path.join(a.outdir, f"testall_{t}.npz")) for t in a.tags]
NAME_R = "AlleleRank (mean of seeds 0-2)"
METH[NAME_R] = rank_S
pair_S = []
for t in a.pair_tags:
    p = os.path.join(a.outdir, f"testscores_{t}.npz")
    if os.path.exists(p):
        pair_S.append(load_S(p))
    else:
        print(f"note: {p} not found; pair-wise models skipped")
NAME_P0, NAME_PP = "pair-wise, no prior", f"pair-wise + tuned prior (w={a.w:g})"
if pair_S:
    METH[NAME_P0] = pair_S
    METH[NAME_PP] = [S + a.w * logprior[None, :] for S in pair_S]
NAME_C = "count prior"
METH[NAME_C] = [np.tile(logprior, (n, 1))]
NAME_M = "MHCflurry 2.0"
if os.path.exists(a.mhc):
    METH[NAME_M] = [load_S(a.mhc)]
else:
    print(f"note: {a.mhc} not found; MHCflurry skipped")
RES, SEEDWISE = {}, {}


def res(name):
    if name not in RES:
        RES[name], SEEDWISE[name] = avg_metr(METH[name])
    return RES[name]


def wmean(x, mask=ALL):
    w = T.weights(mask)
    return float((w * x).sum() / w.sum())


# ================================================================= sanity
if "sanity" in todo:
    print("=" * 100 + "\nSANITY: recomputed reciprocal rank (stable sort) vs the 'mrr' array saved in testall_<tag>.npz")
    for t, S in zip(a.tags, rank_S):
        saved = np.load(os.path.join(a.outdir, f"testall_{t}.npz"))["mrr"].astype(float)
        mine = metr(S)["mrr"]
        diff = np.abs(mine - saved)
        print(f"  {t}: weighted MRR saved {wmean(saved):.4f}, recomputed {wmean(mine):.4f}; peptides that differ {int((diff > 1e-6).sum())}; max |diff| {diff.max():.4f}")
    print("  (small differences come from ties: the saved arrays used an unstable sort, this script and the other post-hoc scripts a stable one)")

# ================================================================= table 3
if "table3" in todo:
    print("\n" + "=" * 100 + "\nTABLE 3 COMPLETED: weighted values on all test peptides, 95% CI over source proteins")
    cols = [("mrr", "MRR"), ("hit1", "Top-1"), ("hit5", "Top-5"), ("hit10", "Top-10")]
    print(f"{'method':36s}" + "".join(f"{c[1]:>24s}" for c in cols))
    rm = random_metr()
    print(f"{'random ranking (exact expectation)':36s}" + "".join(f"{T.fmt(rm[k]):>24s}" for k, _ in cols))
    for name in METH:
        M = res(name)
        print(f"{name:36s}" + "".join(f"{T.fmt(M[k]):>24s}" for k, _ in cols))
    print("  nearest training peptide: Top-10 cannot be computed from saved scores (results/similarity_audit/baseline_nn_test.csv has no top-10 column).")
    print("\nPaired differences in weighted MRR (same peptides, mean of seeds)")
    base = res(NAME_R)["mrr"]
    for name in METH:
        if name != NAME_R:
            print(f"  AlleleRank - {name:36s} {T.fmt(base - res(name)['mrr'], signed=True)}")
    if pair_S:
        print("  (manuscript Section 3.2 reports AlleleRank - pair-wise + tuned prior = +0.0039 (+0.0016 to +0.0062) on the test set; compare the line above)")
    print("\nPer-seed weighted MRR (the intervals above omit this spread)")
    for name in [NAME_R] + ([NAME_P0, NAME_PP] if pair_S else []):
        res(name)
        v = [wmean(m["mrr"]) for m in SEEDWISE[name]]
        print(f"  {name:36s} " + "  ".join(f"{x:.4f}" for x in v) + f"   mean {np.mean(v):.4f}, SD {np.std(v, ddof=1):.4f}, range {max(v) - min(v):.4f}")
    if pair_S:
        v1 = [wmean(m["mrr"]) for m in SEEDWISE[NAME_R]]
        v2 = [wmean(m["mrr"]) for m in SEEDWISE[NAME_PP]]
        print(f"  all nine seed-pair differences (AlleleRank seed i - pair-wise + prior seed j): min {min(x - y for x in v1 for y in v2):+.4f}, max {max(x - y for x in v1 for y in v2):+.4f}")

# ================================================================= overlap
if "overlap" in todo:
    print("\n" + "=" * 100 + "\nVALIDATION-TEST OVERLAP: test peptides that are also validation peptides")
    val_peps = set(d[(d.split == "val") & (d.label == 1)].pep)
    shared = np.array([p in val_peps for p in T.peps])
    print(f"  shared peptides: {int(shared.sum())} of {n} ({100 * shared.mean():.1f}%); 1,821 is the all-rows count that an earlier draft used")
    for lab, mask in [("all test peptides", ALL), ("without the shared peptides", ~shared), ("shared peptides only", shared)]:
        print(f"\n  {lab}: n = {int(mask.sum())}, multi-allele share inside {T.multi[mask].mean():.3f} (weights fix it at {T.W:.3f})")
        for name in [NAME_R] + ([NAME_PP] if pair_S else []) + [NAME_C]:
            print(f"    {name:36s} weighted MRR {T.fmt(res(name)['mrr'], mask)}")
        if pair_S:
            print(f"    AlleleRank - pair-wise + prior       {T.fmt(res(NAME_R)['mrr'] - res(NAME_PP)['mrr'], mask, signed=True)}")
    print("\n  same without re-weighting (plain mean inside the subset)")
    for name in [NAME_R] + ([NAME_PP] if pair_S else []):
        print(f"    {name:36s} without shared {T.fmt(res(name)['mrr'], ~shared, share='own')}")

# ================================================================= alleles
if "alleles" in todo:
    print("\n" + "=" * 100 + "\nALLELE-LEVEL PERFORMANCE (point estimates; no intervals)")
    names = [NAME_R] + ([NAME_PP] if pair_S else []) + [NAME_C]
    rr_allele, rr_best = {}, {}
    for name in names:
        acc = np.zeros((n, A))
        for S in METH[name]:
            acc += 1.0 / (ranks(S) + 1.0)
        rr_allele[name] = acc / len(METH[name])
        rr_best[name] = res(name)["mrr"]
    rows = []
    for j, al in enumerate(T.alleles):
        idx = np.where(K[:, j])[0]
        if len(idx) == 0:
            continue
        r = {"allele": al, "locus": locus[j], "n_train": int(cnt[j]), "n_test": len(idx)}
        for name in names:
            r[f"rr_allele[{name}]"] = rr_allele[name][idx, j].mean()
            r[f"rr_best[{name}]"] = rr_best[name][idx].mean()
        rows.append(r)
    E = pd.DataFrame(rows)
    outcsv = os.path.join(a.outdir, "post_alleles.csv")
    E.to_csv(outcsv, index=False)
    print(f"  {len(E)} alleles have at least one test peptide; per-allele table written to {outcsv}")
    print("  rr_allele = reciprocal rank of that allele itself among the 156; rr_best = best-known-allele reciprocal rank of the peptides listing it")
    Ee = E[E.n_test >= a.min_test]
    print(f"\n  macro averages over the {len(Ee)} alleles with >= {a.min_test} test peptides (peptide-level weighted MRR for comparison: "
          f"{wmean(res(NAME_R)['mrr']):.3f})")
    print(f"  {'':36s}{'allele-specific RR':>22s}{'best-positive RR':>22s}")
    for name in names:
        print(f"  {name:36s}{Ee[f'rr_allele[{name}]'].mean():>22.3f}{Ee[f'rr_best[{name}]'].mean():>22.3f}")
    print("\n  by training-count quartile of those alleles (rarest first); allele-specific / best-positive RR")
    q = pd.qcut(Ee.n_train, 4, labels=False, duplicates="drop")
    for g in sorted(q.unique()):
        s = Ee[q == g]
        print(f"   Q{g + 1}: {len(s):3d} alleles, training positives {int(s.n_train.min())}-{int(s.n_train.max())}, test peptides {int(s.n_test.sum())}; "
              + "; ".join(f"{name.split(' (')[0]} {s[f'rr_allele[{name}]'].mean():.3f}/{s[f'rr_best[{name}]'].mean():.3f}" for name in names))
    print("\n  by locus")
    for L in sorted(Ee.locus.unique()):
        s = Ee[Ee.locus == L]
        print(f"   HLA-{L}: {len(s):3d} alleles; " + "; ".join(f"{name.split(' (')[0]} {s[f'rr_allele[{name}]'].mean():.3f}/{s[f'rr_best[{name}]'].mean():.3f}" for name in names))
    for name in names:
        rho = pd.Series(np.log10(Ee.n_train + 1.0).values).corr(pd.Series(Ee[f"rr_allele[{name}]"].values), method="spearman")
        print(f"  Spearman(log10 training positives, allele-specific RR), {name}: {rho:+.3f}")
    print("\n  alleles with the lowest allele-specific RR for AlleleRank (n_test >= %d):" % a.min_test)
    print(Ee.sort_values(f"rr_allele[{NAME_R}]").head(10)[["allele", "n_train", "n_test", f"rr_allele[{NAME_R}]"]].to_string(index=False))

# ================================================================= metrics
if "metrics" in todo:
    print("\n" + "=" * 100 + "\nRANKING METRICS BEYOND BEST-POSITIVE MRR (weighted; 95% CI over source proteins)")
    keys = [("mrr", "MRR"), ("hit5", "Hit@5"), ("hit10", "Hit@10"), ("recall5", "Recall@5"), ("recall10", "Recall@10"), ("map", "MAP"), ("ndcg10", "nDCG@10")]
    print(f"{'method':36s}" + "".join(f"{k[1]:>23s}" for k in keys) + f"{'median best rank':>18s}")
    rm = random_metr()
    print(f"{'random ranking (expectation)':36s}" + "".join(f"{(T.fmt(rm[k]) if not np.isnan(rm[k]).any() else 'n/a'):>23s}" for k, _ in keys) + f"{'':>18s}")
    for name in METH:
        M = res(name)
        med = np.median([np.median(m["best"]) for m in SEEDWISE[name]])
        print(f"{name:36s}" + "".join(f"{T.fmt(M[k]):>23s}" for k, _ in keys) + f"{med:>18.1f}")
    print("  Recall@k = share of a peptide's known alleles inside the first k; MAP and nDCG@10 use all known alleles (binary relevance).")
    print("  Hit@k is the manuscript's 'top-k'; the median is of the best-positive rank over peptides (mean over seeds of the median).")

# ================================================================= offset
if "offset" in todo:
    print("\n" + "=" * 100 + "\nALLELE OFFSETS: how much of the ranking comes from a per-allele score level that does not depend on the peptide")
    print("  mu_a = mean score of allele a over the test peptides (uses no label).  'implied prior' ranks every peptide by mu_a alone;")
    print("  'centred' subtracts mu_a; 'z' also divides by the allele's SD; '+ prior' adds w * log(training count + 1) to the centred score.")
    print("  Exploratory: w is not tuned here.\n")
    mod = [NAME_R] + ([NAME_P0, NAME_PP] if pair_S else [])
    for name in mod:
        acc = {}
        rho = []
        for S in METH[name]:
            mu, sd = S.mean(0), S.std(0) + 1e-9
            rho.append(pd.Series(mu).corr(pd.Series(logprior), method="spearman"))
            variants = {"raw": S, "implied prior only (mu_a)": np.tile(mu, (n, 1)), "centred": S - mu, "z-scored": (S - mu) / sd,
                        "centred + 0.5 prior": S - mu + 0.5 * logprior, f"centred + {a.w:g} prior": S - mu + a.w * logprior}
            for k, V in variants.items():
                acc.setdefault(k, []).append(metr(V)["mrr"])
        print(f"  {name}   Spearman(mean score, log count) per seed: " + ", ".join(f"{r:+.2f}" for r in rho))
        raw = np.mean(acc["raw"], axis=0)
        for k, v in acc.items():
            x = np.mean(v, axis=0)
            print(f"     {k:30s} weighted MRR {T.fmt(x)}" + ("" if k == "raw" else f"   vs raw {T.fmt(x - raw, signed=True)}"))
        print()

# ================================================================= baselines
if "baselines" in todo:
    print("=" * 100 + "\nMOTIF BASELINES trained on the training split only (no ESM-2, no MCNN)")
    t0 = time.time()
    LUT = np.full(256, 20, np.uint8)
    for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY"):
        LUT[ord(c)] = i
    POS = {0: "N1", 1: "N2", 2: "N3", 3: "N4", 4: "C4", 5: "C3", 6: "C2", 7: "C1"}

    def enc(peps):
        m = len(peps)
        codes = np.zeros((m, 8), np.int16)
        lens = np.zeros(m, int)
        comp = np.zeros((m, 20), np.float32)
        for i, p in enumerate(peps):
            b = LUT[np.frombuffer(p.encode("ascii", "replace"), np.uint8)]
            L = len(b)
            lens[i] = L
            codes[i] = b[np.clip([0, 1, 2, 3, L - 4, L - 3, L - 2, L - 1], 0, L - 1)]
            comp[i] = np.bincount(b, minlength=21)[:20] / L
        return codes, np.clip(lens - 8, 0, 7), comp

    tr = d[(d.split == "train") & (d.label == 1) & d.mhc.isin(list(aidx))]
    tr_peps = sorted(set(tr.pep))
    tp_i = {p: i for i, p in enumerate(tr_peps)}
    Ctr, Ltr, Xtr = enc(tr_peps)
    pa = tr.mhc.map(aidx).values
    pp = tr.pep.map(tp_i).values
    na = np.bincount(pa, minlength=A).astype(float)
    print(f"  training: {len(tr_peps)} peptides, {len(tr)} peptide-allele pairs; encoded in {time.time() - t0:.0f} s")

    vd = d[(d.split == "val") & (d.label == 1) & d.mhc.isin(list(aidx))]
    vk = vd.groupby("pep").mhc.apply(lambda s: sorted(set(aidx[x] for x in s)))
    vp = sorted(vk.index)
    rv = np.random.default_rng(a.seed)
    if len(vp) > a.val_n:
        vp = sorted(rv.choice(vp, a.val_n, replace=False))
    Cv, Lv, Xv = enc(vp)
    Kv = np.zeros((len(vp), A), bool)
    for i, p in enumerate(vp):
        Kv[i, vk[p]] = True
    print(f"  tuning: {len(vp)} validation peptides, validation-split labels only")

    def mrr_of(S, Km):
        R = ranks(S)
        return float((1.0 / (np.where(Km, R, A).min(1) + 1)).mean())

    NBF = [0, 1, 2, 5, 6, 7]
    ANCH = [1, 7]
    cntF = {f: np.bincount(pa * 21 + Ctr[pp, f], minlength=A * 21).reshape(A, 21).astype(float) for f in range(8)}
    gF = {f: (cntF[f].sum(0) + 1.0) / (cntF[f].sum() + 21.0) for f in cntF}
    cntL = np.bincount(pa * 8 + Ltr[pp], minlength=A * 8).reshape(A, 8).astype(float)
    gL = (cntL.sum(0) + 1.0) / (cntL.sum() + 8.0)

    def tables(alpha):
        lp = {f: np.log((cntF[f] + alpha * gF[f][None, :]) / (na[:, None] + alpha)) for f in cntF}
        ll = np.log((cntL + alpha * gL[None, :]) / (na[:, None] + alpha))
        return lp, ll

    def nb(C, Ln, lp, ll, feats, use_len=True, use_prior=True):
        S = np.zeros((len(C), A))
        for f in feats:
            S += lp[f][:, C[:, f]].T
        if use_len:
            S += ll[:, Ln].T
        if use_prior:
            S += logprior[None, :]
        return S

    best_alpha, best_v = None, -1
    for alpha in [0.5, 2, 8, 32, 128]:
        lp, ll = tables(alpha)
        v = mrr_of(nb(Cv, Lv, lp, ll, NBF), Kv)
        print(f"    smoothing alpha {alpha:>5}: validation MRR (naive Bayes, six positions + length + prior) {v:.4f}")
        if v > best_v:
            best_alpha, best_v = alpha, v
    print(f"  chosen alpha = {best_alpha} (validation only)")
    lp, ll = tables(best_alpha)
    Cte, Lte, Xte = enc(T.peps)
    BL = {}
    BL["naive Bayes: N1-N3, C3-C1, length, prior"] = nb(Cte, Lte, lp, ll, NBF)
    BL["naive Bayes: same, no prior (motif only)"] = nb(Cte, Lte, lp, ll, NBF, use_prior=False)
    BL["naive Bayes: anchors N2 + C1 only, prior"] = nb(Cte, Lte, lp, ll, ANCH, use_len=False)
    BL["length-conditioned prior"] = nb(Cte, Lte, lp, ll, [], use_len=True)

    # ---- multinomial logistic regression on positional one-hot features (softmax over the 156 alleles)
    D = 8 * 21 + 8 + 20

    def feats(C, Ln, X, idx):
        B = len(idx)
        F = np.zeros((B, D), np.float32)
        r = np.arange(B)
        for f in range(8):
            F[r, f * 21 + C[idx, f]] = 1
        F[r, 168 + Ln[idx]] = 1
        F[:, 176:] = X[idx]
        return F

    trk = tr.groupby("pep").mhc.apply(lambda s: sorted(set(aidx[x] for x in s)))
    ptr_cols = [trk[p] for p in tr_peps]
    W = np.zeros((D, A), np.float32)
    b = (logprior - logprior.mean()).astype(np.float32)
    mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
    rng = np.random.default_rng(a.seed)
    step, lr, lam, bs = 0, 3e-3, 1e-6, 2048
    best_v2, best_ep, bestWb = -1, 0, None
    for ep in range(1, a.epochs + 1):
        perm = rng.permutation(len(tr_peps))
        for s0 in range(0, len(perm), bs):
            idx = perm[s0:s0 + bs]
            X = feats(Ctr, Ltr, Xtr, idx)
            Y = np.zeros((len(idx), A), np.float32)
            for j, i in enumerate(idx):
                Y[j, ptr_cols[i]] = 1.0 / len(ptr_cols[i])
            Z = X @ W + b
            Z -= Z.max(1, keepdims=True)
            P = np.exp(Z)
            P /= P.sum(1, keepdims=True)
            G = (P - Y) / len(idx)
            gW, gb = X.T @ G + lam * W, G.sum(0)
            step += 1
            for p_, g_, m_, v_ in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m_ *= 0.9; m_ += 0.1 * g_
                v_ *= 0.999; v_ += 0.001 * g_ * g_
                p_ -= lr * (m_ / (1 - 0.9 ** step)) / (np.sqrt(v_ / (1 - 0.999 ** step)) + 1e-8)
        Sv = feats(Cv, Lv, Xv, np.arange(len(vp))) @ W + b
        v = mrr_of(Sv.astype(np.float64), Kv)
        print(f"    logistic regression epoch {ep:2d}: validation MRR {v:.4f}")
        if v > best_v2:
            best_v2, best_ep, bestWb = v, ep, (W.copy(), b.copy())
    W, b = bestWb
    print(f"  chosen epoch = {best_ep} (validation only)")
    BL["multinomial logistic regression, positional one-hot"] = (feats(Cte, Lte, Xte, np.arange(n)) @ W + b).astype(np.float64)

    print(f"\n  TEST (weighted MRR, 95% CI over source proteins); baselines were trained on the training split only")
    ref = res(NAME_R)["mrr"]
    refp = res(NAME_PP)["mrr"] if pair_S else None
    print(f"  {'method':58s}{'weighted MRR':>22s}{'Hit@5':>22s}   minus AlleleRank")
    print(f"  {NAME_R:58s}{T.fmt(ref):>22s}{T.fmt(res(NAME_R)['hit5']):>22s}")
    for k, S in BL.items():
        M = metr(S)
        print(f"  {k:58s}{T.fmt(M['mrr']):>22s}{T.fmt(M['hit5']):>22s}   {T.fmt(M['mrr'] - ref, signed=True)}")
    print("  (if a simple motif model came close to AlleleRank, the value of ESM-2 + MCNN would need re-examining; the lines above show how far apart they are)")
    print(f"  baselines done in {time.time() - t0:.0f} s")

print("\nNotes: every analysis above is post hoc (added after the test split was scored); intervals omit training-seed variance;")
print("all values are lower bounds because an allele without a label is untested.")
