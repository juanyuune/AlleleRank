"""POST HOC. Controlled loss comparison with ONE simple architecture, and a similarity breakdown (CPU only; no GPU, no ESM-2).

Why: the full-data comparison of ranking loss and pair-wise loss differs in more than the loss (flank encoder, negatives,
batch size, training exposure).  Here every model is the same linear map from positional one-hot features of the peptide to
156 allele scores (features: residues at N1-N4 and C4-C1, length, amino-acid composition; 196 inputs, 156 outputs), trained on
the training split only, with identical features, optimiser, learning rate, batch size and number of epochs.  Only the loss
differs:

  bce_rows        pair-wise binary cross-entropy on the released rows: positives and Swiss-Prot decoys, one allele per row
                  (the way the paper's pair-wise models are trained)
  bce_dense       binary cross-entropy over all 156 alleles of each training peptide: known alleles 1, all others 0
                  (the same candidate alleles as the ranking losses)
  softmax_multi   softmax over all 156 alleles; target spread evenly over the peptide's known training alleles
  softmax16       AlleleRank's scheme: one known allele as positive plus 15 other alleles drawn at random (with replacement,
                  never a known allele of that peptide); softmax over these 16
  softmax_multi_priorinit   as softmax_multi, but the allele bias starts at log(training count) (the model of the first
                  post-hoc run; it already contains a frequency prior)
Biases start at 0 in all other models, so any frequency offset has to be learned from the loss alone.

For every model the epoch is chosen on validation peptides (validation-split labels only) at prior weight 0, and a second
version adds w * log(training count + 1) to the scores with w and the epoch chosen jointly on validation peptides
(w in {0, 0.25, 0.5, 1, 1.5, 2}).  The test split is scored once per model and seed.  Seeds change initialisation and
sampling only.  Each run reports the Spearman correlation between the mean allele score and log training count (a frequency
offset in the scores) and the MRR obtained by ranking every peptide by that mean score alone.

Second part: weighted test MRR by distance to the nearest training peptide (the strata of Table 4), read from
results/similarity_audit/similarity_peptides.csv, for AlleleRank, the tuned pair-wise control and every model above.

  python scripts/post_hoc/post_linear_loss_control.py --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 \
      --pair_tags full_pair_s0 full_pair_s1 full_pair_s2 --outdir $W/results/final --data $W/derived/el_train_dedup_split.csv \
      --sim_csv $W/results/similarity_audit/similarity_peptides.csv | tee $W/results/final/post_linear_loss_control.txt

Everything here is post hoc.  The linear models are baselines written for this check, not published predictors.
"""
import argparse, math, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import Test

VARIANTS = ["bce_rows", "bce_dense", "softmax_multi", "softmax16", "softmax_multi_priorinit"]
ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--pair_tags", nargs="*", default=[])
ap.add_argument("--w", type=float, default=1.0, help="prior weight tuned for the full-data pair-wise models")
ap.add_argument("--outdir", default="results/final")
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--sim_csv", default="results/similarity_audit/similarity_peptides.csv")
ap.add_argument("--variants", nargs="*", default=VARIANTS, choices=VARIANTS)
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--val_n", type=int, default=5000)
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
WGRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]

T = Test(a.tags, a.outdir, a.data, 0, a.boot)
n, A = T.n, len(T.alleles)
d = T.d
aidx = {x: i for i, x in enumerate(T.alleles)}
K = np.zeros((n, A), bool)
for i, k in enumerate(T.known):
    K[i, k] = True
cnt = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(T.alleles).fillna(0).values
logprior = np.log(cnt + 1.0)
ALL = np.ones(n, bool)
print(f"{n} test peptides, {A} alleles, true multi share {T.W:.3f}; seeds {a.seeds}; epochs {a.epochs}; post hoc, CPU only\n")


def ranks(S):
    order = np.argsort(-S, axis=1, kind="stable")
    R = np.empty(order.shape, dtype=np.int32)
    R[np.arange(S.shape[0])[:, None], order] = np.arange(S.shape[1], dtype=np.int32)[None, :]
    return R


def rr_hit5(S, Km):
    best = np.where(Km, ranks(S), A).min(1)
    return 1.0 / (best + 1.0), (best < 5) * 1.0


def load_S(path):
    z = np.load(path, allow_pickle=False)
    if [str(x) for x in z["peptides"]] != T.peps or [str(x) for x in z["alleles"]] != T.alleles:
        sys.exit(f"{path}: peptides or alleles differ")
    return z["S"].astype(np.float64)


# ------------------------------------------------------------ reference models from saved scores
REF = {}
rr = np.mean([rr_hit5(load_S(os.path.join(a.outdir, f"testall_{t}.npz")), K)[0] for t in a.tags], axis=0)
REF["AlleleRank (mean of seeds 0-2)"] = rr
pairp = [os.path.join(a.outdir, f"testscores_{t}.npz") for t in a.pair_tags]
if pairp and all(os.path.exists(p) for p in pairp):
    REF[f"pair-wise + tuned prior (w={a.w:g}), full-data"] = np.mean(
        [rr_hit5(load_S(p) + a.w * logprior[None, :], K)[0] for p in pairp], axis=0)
else:
    print("note: pair-wise score files missing; that reference row is skipped")
REF["count prior"] = rr_hit5(np.tile(logprior, (n, 1)), K)[0]
base = REF["AlleleRank (mean of seeds 0-2)"]

# ------------------------------------------------------------ features
LUT = np.full(256, 20, np.uint8)
for i, c in enumerate("ACDEFGHIKLMNPQRSTVWY"):
    LUT[ord(c)] = i
D = 8 * 21 + 8 + 20


def enc(peps):
    m = len(peps)
    codes = np.zeros((m, 8), np.int16)
    lens = np.zeros(m, np.int16)
    comp = np.zeros((m, 20), np.float32)
    for i, p in enumerate(peps):
        b = LUT[np.frombuffer(p.encode("ascii", "replace"), np.uint8)]
        L = len(b)
        lens[i] = min(max(L - 8, 0), 7)
        codes[i] = b[np.clip([0, 1, 2, 3, L - 4, L - 3, L - 2, L - 1], 0, L - 1)]
        comp[i] = np.bincount(b, minlength=21)[:20] / L
    return codes, lens, comp


def feats(E, idx):
    C, Ln, X = E
    B = len(idx)
    F = np.zeros((B, D), np.float32)
    r = np.arange(B)
    for f in range(8):
        F[r, f * 21 + C[idx, f]] = 1
    F[r, 168 + Ln[idx]] = 1
    F[:, 176:] = X[idx]
    return F


t0 = time.time()
tr = d[(d.split == "train") & d.mhc.isin(list(aidx))]
trp = tr[tr.label == 1]
pos_peps = sorted(set(trp.pep))
pp_i = {p: i for i, p in enumerate(pos_peps)}
Epos = enc(pos_peps)
pair_p = trp.pep.map(pp_i).values
pair_a = trp.mhc.map(aidx).values
Ktr = np.zeros((len(pos_peps), A), bool)
Ktr[pair_p, pair_a] = True
nknown = Ktr.sum(1)
print(f"training positives: {len(pos_peps)} peptides, {len(trp)} pairs; encoded in {time.time() - t0:.0f} s")
if "bce_rows" in a.variants:
    rows_peps = sorted(set(tr.pep))
    ri = {p: i for i, p in enumerate(rows_peps)}
    Erows = enc(rows_peps)
    row_p = tr.pep.map(ri).values
    row_a = tr.mhc.map(aidx).values
    row_y = tr.label.values.astype(np.float32)
    print(f"released training rows: {len(tr)} ({int(row_y.sum())} positives, {len(tr) - int(row_y.sum())} decoy rows); encoded in {time.time() - t0:.0f} s")

vd = d[(d.split == "val") & (d.label == 1) & d.mhc.isin(list(aidx))]
vk = vd.groupby("pep").mhc.apply(lambda s: sorted(set(aidx[x] for x in s)))
vp = sorted(vk.index)
if len(vp) > a.val_n:
    vp = sorted(np.random.default_rng(0).choice(vp, a.val_n, replace=False))
Ev = enc(vp)
Fv = feats(Ev, np.arange(len(vp)))
Kv = np.zeros((len(vp), A), bool)
for i, p in enumerate(vp):
    Kv[i, vk[p]] = True
Et = enc(T.peps)
Ft = feats(Et, np.arange(n))
print(f"validation: {len(vp)} peptides (validation-split labels only); test features ready ({time.time() - t0:.0f} s)\n")


def val_mrr(S):
    return float(rr_hit5(S, Kv)[0].mean())


class Adam:
    def __init__(self, W, b, lr):
        self.p, self.lr, self.t = [W, b], lr, 0
        self.m = [np.zeros_like(x) for x in self.p]
        self.v = [np.zeros_like(x) for x in self.p]

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def epoch_batches(variant, rng):
    """yield (X, G-builder inputs) per batch; returns generator of (idx_array)"""
    N = len(row_p) if variant == "bce_rows" else (len(pair_p) if variant == "softmax16" else len(pos_peps))
    perm = rng.permutation(N)
    for s in range(0, N, a.batch):
        yield perm[s:s + a.batch]


def grad(variant, idx, W, b, rng):
    B = len(idx)
    r = np.arange(B)
    if variant == "bce_rows":
        X = feats(Erows, row_p[idx])
        al = row_a[idx]
        z = (X @ W + b)[r, al]
        pz = 1.0 / (1.0 + np.exp(-z))
        G = np.zeros((B, A), np.float32)
        G[r, al] = (pz - row_y[idx]) / B
    elif variant == "bce_dense":
        X = feats(Epos, idx)
        P = 1.0 / (1.0 + np.exp(-(X @ W + b)))
        G = (P - Ktr[idx]) / B
    elif variant in ("softmax_multi", "softmax_multi_priorinit"):
        X = feats(Epos, idx)
        P = softmax(X @ W + b)
        G = (P - Ktr[idx] / nknown[idx][:, None]) / B
    else:  # softmax16
        pi, pa = pair_p[idx], pair_a[idx]
        X = feats(Epos, pi)
        neg = rng.integers(0, A, (B, 15))
        for _ in range(6):
            bad = Ktr[pi[:, None], neg]
            if not bad.any():
                break
            neg[bad] = rng.integers(0, A, int(bad.sum()))
        cols = np.concatenate([pa[:, None], neg], axis=1)
        Z = X @ W + b
        P = softmax(np.take_along_axis(Z, cols, 1))
        P[:, 0] -= 1.0
        G = np.zeros((B, A), np.float32)
        np.add.at(G, (r[:, None], cols), (P / B).astype(np.float32))
    return X.T @ G.astype(np.float32), G.sum(0)


def run(variant, seed):
    rng = np.random.default_rng(seed)
    W = (rng.normal(0, 0.01, (D, A))).astype(np.float32)
    b = (logprior - logprior.mean()).astype(np.float32) if variant == "softmax_multi_priorinit" else np.zeros(A, np.float32)
    opt = Adam(W, b, a.lr)
    best0 = (-1.0, None, 0)
    bestp = (-1.0, None, 0, 0.0)
    for ep in range(1, a.epochs + 1):
        for idx in epoch_batches(variant, rng):
            gW, gb = grad(variant, idx, W, b, rng)
            opt.step([gW + 1e-6 * W, gb])
        Sv = (Fv @ W + b).astype(np.float64)
        v0 = val_mrr(Sv)
        if v0 > best0[0]:
            best0 = (v0, (W.copy(), b.copy()), ep)
        for w in WGRID:
            vw = v0 if w == 0 else val_mrr(Sv + w * logprior[None, :])
            if vw > bestp[0]:
                bestp = (vw, (W.copy(), b.copy()), ep, w)
    out = {}
    for lab, (v, (Wb, bb), ep, w) in {"no prior": (best0[0], best0[1], best0[2], 0.0), "tuned prior": bestp}.items():
        S = (Ft @ Wb + bb).astype(np.float64)
        mu = S.mean(0)
        rr_, h5 = rr_hit5(S + w * logprior[None, :], K)
        out[lab] = {"rr": rr_, "h5": h5, "ep": ep, "w": w, "val": v,
                    "rho": float(pd.Series(mu).corr(pd.Series(logprior), method="spearman")),
                    "rr_mu": float(rr_hit5(np.tile(mu, (n, 1)), K)[0].mean()), "S0": S if lab == "no prior" else None}
    return out


RESULTS = {}
for variant in a.variants:
    t1 = time.time()
    print(f"=== {variant}")
    runs = []
    for sd in a.seeds:
        o = run(variant, sd)
        runs.append(o)
        print(f"   seed {sd}: no prior: epoch {o['no prior']['ep']}, validation MRR {o['no prior']['val']:.4f}, test MRR {T.fmt(o['no prior']['rr'])}; "
              f"tuned prior: epoch {o['tuned prior']['ep']}, w {o['tuned prior']['w']:g}, validation {o['tuned prior']['val']:.4f}, test {T.fmt(o['tuned prior']['rr'])}  [{time.time() - t1:.0f} s]", flush=True)
    RESULTS[variant] = runs

print("\n" + "=" * 110 + "\nTEST RESULTS: weighted MRR (95% CI over source proteins; mean of seeds; per-seed values after the CI)")
print(f"  {'model':58s}{'weighted MRR':>24s}{'minus AlleleRank':>26s}   per-seed")
for k, v in REF.items():
    print(f"  {k:58s}{T.fmt(v):>24s}{(T.fmt(v - base, signed=True) if k != 'AlleleRank (mean of seeds 0-2)' else ''):>26s}")
STRATA_ARR = dict(REF)
for variant in a.variants:
    for lab in ["no prior", "tuned prior"]:
        rrs = [r[lab]["rr"] for r in RESULTS[variant]]
        m = np.mean(rrs, axis=0)
        name = f"linear, {variant}, {lab}"
        STRATA_ARR[name] = m
        ps = ", ".join(f"{float((T.weights(ALL) * x).sum() / T.weights(ALL).sum()):.3f}" for x in rrs)
        print(f"  {name:58s}{T.fmt(m):>24s}{T.fmt(m - base, signed=True):>26s}   {ps}")
print("\nLOSS EFFECT AT FIXED ARCHITECTURE (paired, same peptides; mean of seeds)")
for lab in ["no prior", "tuned prior"]:
    for v1, v2 in [("softmax_multi", "bce_dense"), ("softmax_multi", "bce_rows"), ("softmax16", "bce_dense"), ("softmax16", "bce_rows"), ("softmax16", "softmax_multi")]:
        k1, k2 = f"linear, {v1}, {lab}", f"linear, {v2}, {lab}"
        if k1 in STRATA_ARR and k2 in STRATA_ARR:
            print(f"  {lab:12s} {v1:15s} - {v2:15s} {T.fmt(STRATA_ARR[k1] - STRATA_ARR[k2], signed=True)}")
print("  (the loss comparison is for a linear model with these features only; it says nothing about ESM-2 + MCNN)")

print("\nFREQUENCY OFFSET IN THE SCORES (models without added prior; mean score per allele over the test peptides)")
print(f"  {'variant':26s}{'Spearman(mean score, log count), per seed':>46s}{'MRR from mean score alone':>30s}")
for variant in a.variants:
    r_ = [r["no prior"] for r in RESULTS[variant]]
    rho_s = ", ".join("%+.2f" % x["rho"] for x in r_)
    mu_s = ", ".join("%.3f" % x["rr_mu"] for x in r_)
    print(f"  {variant:26s}{rho_s:>46s}{mu_s:>30s}")
print(f"  count prior itself: MRR {REF['count prior'].mean():.3f}")
print("  chosen prior weights on validation (tuned-prior versions): " + "; ".join(
    f"{v}: " + ",".join(f"{r['tuned prior']['w']:g}" for r in RESULTS[v]) for v in a.variants))

# ------------------------------------------------------------ similarity strata
print("\n" + "=" * 110 + "\nWEIGHTED TEST MRR BY DISTANCE TO THE NEAREST TRAINING PEPTIDE (same-length training positives, Hamming distance)")
if os.path.exists(a.sim_csv):
    sm = pd.read_csv(a.sim_csv)
    sm = sm[sm.split == "test"].drop_duplicates("pep").set_index("pep")
    md = sm.min_dist.reindex(T.peps).values
    strata = [("1 substitution", md == 1), ("2 substitutions", md == 2), ("none within 2", md == 3)]
    print("  " + f"{'model':58s}" + "".join(f"{lab + f' (n={int(m.sum())})':>26s}" for lab, m in strata))
    for k, v in STRATA_ARR.items():
        print(f"  {k:58s}" + "".join(f"{T.fmt(v, m):>26s}" for lab, m in strata))
    print("\n  paired difference to AlleleRank inside each stratum")
    for k, v in STRATA_ARR.items():
        if k.startswith("AlleleRank"):
            continue
        print(f"  {k:58s}" + "".join(f"{T.fmt(base - v, m, signed=True):>26s}" for lab, m in strata) + "   (AlleleRank minus model)")
else:
    print(f"  {a.sim_csv} not found; strata skipped")
print("\nNotes: post hoc; seeds change initialisation and sampling only; intervals omit seed variance; all values are lower bounds.")
