"""POST HOC (CPU only). Positional linear models on the external IEDB T-cell peptides, compared with AlleleRank.

Question: does AlleleRank do better than a simple positional linear model on peptides from a different source (IEDB T-cell
assays) than the MUNIS eluted ligands it was trained on?  The linear models use the same features as in
post_linear_loss_control.py (residues at N1-N4 and C4-C1, length, amino-acid composition; 196 inputs, 156 outputs), are
trained on the MUNIS training split only, and choose their epoch and prior weight on MUNIS validation peptides (labels of
the validation split only).  T-cell peptides are scored once per model and seed; nothing is tuned on them.

Conventions follow scripts/score_tcell.py and combine_tcell.py: candidates are the 156 HLA alleles of the MUNIS data; known
alleles are those of derived/tcell_test_peptides.csv ('all' and 'strict' subsets); flanks are not used; the headline value
is the plain mean over peptides; intervals resample PEPTIDES (the table has no antigen identifier, so they are probably too
narrow) and omit the seed spread.  AlleleRank per-peptide values come from results/tcell/tcell_<tag>_pp.npz (saved by
score_tcell.py); the mean over the three seeds is taken per peptide, as in combine_tcell.py.

  python scripts/post_hoc/post_linear_tcell.py --data $W/derived/el_train_dedup_split.csv \
      --peptides $W/derived/tcell_test_peptides.csv --tcell_dir $W/results/tcell \
      --tags full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2 | tee $W/results/final/post_linear_tcell.txt

Everything here is post hoc.  The linear models are baselines written for this check, not published predictors.
"""
import argparse, os, re, sys, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--peptides", default="derived/tcell_test_peptides.csv")
ap.add_argument("--tcell_dir", default="results/tcell")
ap.add_argument("--tags", nargs="+", required=True, help="AlleleRank tags scored on the T-cell set (seeds)")
ap.add_argument("--variants", nargs="*", default=["softmax_multi", "softmax16", "bce_dense"],
                choices=["softmax_multi", "softmax16", "bce_dense"])
ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--batch", type=int, default=2048)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--val_n", type=int, default=5000)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
a = ap.parse_args()
WGRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]

_ALLELE = re.compile(r"HLA-([A-G])\*?\s*(\d{2,3})\s*:?\s*(\d{2,3})")


def tc_norm(x):
    x = str(x).strip()
    m = _ALLELE.search(x)
    return f"HLA-{m.group(1)}{m.group(2)}{m.group(3)}" if m else x.upper().replace("*", "").replace(":", "").replace(" ", "")


def per_peptide(S, known):
    order = np.argsort(-S, axis=1, kind="stable")
    R = np.empty(order.shape, dtype=np.int32)
    R[np.arange(S.shape[0])[:, None], order] = np.arange(S.shape[1], dtype=np.int32)[None, :]
    best = np.array([R[i, k].min() for i, k in enumerate(known)])
    return {"mrr": 1.0 / (best + 1), "top1": (best < 1) * 1.0, "top5": (best < 5) * 1.0, "top10": (best < 10) * 1.0,
            "recall5": np.array([np.mean(R[i, k] < 5) for i, k in enumerate(known)])}


# ------------------------------------------------------------ MUNIS data
d = pd.read_csv(a.data, keep_default_na=False, na_values=[""])
d["is_hla"] = d.is_hla.astype(str).str.lower().isin(["true", "1"])
d = d[d.is_hla]
alleles = sorted(set(str(x) for x in d.mhc.unique() if str(x).startswith("HLA")))
A = len(alleles)
aidx = {x: i for i, x in enumerate(alleles)}
norm2col = {tc_norm(x): j for x, j in aidx.items()}
cnt = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(alleles).fillna(0).values
logprior = np.log1p(cnt)

# ------------------------------------------------------------ T-cell table
tab = pd.read_csv(a.peptides, keep_default_na=False)
known_all, known_strict = [], []
for r in tab.itertuples(index=False):
    ks = [norm2col[x] for x in str(r.alleles).split("|") if x in norm2col]
    st = [norm2col[x] for x in str(r.strict_alleles).split("|") if x and x in norm2col]
    if len(ks) != int(r.n_alleles):
        sys.exit(f"allele name mismatch for {r.pep}: {r.alleles}")
    known_all.append(ks)
    known_strict.append(st)
SUBSETS = {"all": np.array([i for i, k in enumerate(known_all) if k]),
           "strict": np.array([i for i, k in enumerate(known_strict) if k])}
KN = {"all": known_all, "strict": known_strict}
pep_pos = {p: i for i, p in enumerate(tab.pep)}
print(f"{A} candidate alleles; T-cell table: {len(tab)} peptides, strict subset {len(SUBSETS['strict'])}; "
      f"seeds {a.seeds}; epochs {a.epochs}; post hoc, CPU only\n")

# ------------------------------------------------------------ AlleleRank per-peptide values (saved by score_tcell.py)
AR = {}
for sub in SUBSETS:
    zs = [np.load(os.path.join(a.tcell_dir, f"tcell_{t}_pp.npz"), allow_pickle=True) for t in a.tags]
    peps = [str(x) for x in zs[0][f"{sub}/pep"]]
    for z in zs[1:]:
        if [str(x) for x in z[f"{sub}/pep"]] != peps:
            sys.exit("peptide order differs between AlleleRank seeds")
    where = np.array([pep_pos[p] for p in peps])
    if not np.array_equal(where, SUBSETS[sub]):
        sys.exit(f"{sub}: peptides in tcell_*_pp.npz differ from the peptide table")
    AR[sub] = {m: {k: np.mean([z[f"{sub}/{m}/{k}"] for z in zs], axis=0) for k in ["mrr", "top1", "top5", "top10", "recall5"]}
               for m in ["model", "prior"]}
    AR[sub]["seeds"] = [z[f"{sub}/model/mrr"] for z in zs]

# ------------------------------------------------------------ features and training (as in post_linear_loss_control.py)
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


tr = d[(d.split == "train") & (d.label == 1) & d.mhc.isin(list(aidx))]
pos_peps = sorted(set(tr.pep))
pp_i = {p: i for i, p in enumerate(pos_peps)}
Epos = enc(pos_peps)
pair_p = tr.pep.map(pp_i).values
pair_a = tr.mhc.map(aidx).values
Ktr = np.zeros((len(pos_peps), A), bool)
Ktr[pair_p, pair_a] = True
nknown = Ktr.sum(1)

vd = d[(d.split == "val") & (d.label == 1) & d.mhc.isin(list(aidx))]
vk = vd.groupby("pep").mhc.apply(lambda s: sorted(set(aidx[x] for x in s)))
vp = sorted(vk.index)
if len(vp) > a.val_n:
    vp = sorted(np.random.default_rng(0).choice(vp, a.val_n, replace=False))
Fv = feats(enc(vp), np.arange(len(vp)))
Kv = np.zeros((len(vp), A), bool)
for i, p in enumerate(vp):
    Kv[i, vk[p]] = True
Etc = enc(list(tab.pep))
Ftc = feats(Etc, np.arange(len(tab)))
print(f"training positives {len(pos_peps)} peptides / {len(pair_p)} pairs; validation {len(vp)} peptides; T-cell features ready\n")


def val_mrr(S):
    order = np.argsort(-S, axis=1, kind="stable")
    R = np.empty(order.shape, dtype=np.int32)
    R[np.arange(S.shape[0])[:, None], order] = np.arange(S.shape[1], dtype=np.int32)[None, :]
    best = np.where(Kv, R, A).min(1)
    return float((1.0 / (best + 1.0)).mean())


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


def grad(variant, idx, W, b, rng):
    B = len(idx)
    r = np.arange(B)
    if variant == "bce_dense":
        X = feats(Epos, idx)
        P = 1.0 / (1.0 + np.exp(-(X @ W + b)))
        G = (P - Ktr[idx]) / B
    elif variant == "softmax_multi":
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


def train(variant, seed):
    """returns {'no prior': S_tcell, 'tuned prior': S_tcell + w*prior}, and the chosen (epoch, w) for each"""
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (D, A)).astype(np.float32)
    b = np.zeros(A, np.float32)
    opt = Adam(W, b, a.lr)
    N = len(pair_p) if variant == "softmax16" else len(pos_peps)
    best0 = (-1.0, None, 0)
    bestp = (-1.0, None, 0, 0.0)
    for ep in range(1, a.epochs + 1):
        perm = rng.permutation(N)
        for s in range(0, N, a.batch):
            gW, gb = grad(variant, perm[s:s + a.batch], W, b, rng)
            opt.step([gW + 1e-6 * W, gb])
        Sv = (Fv @ W + b).astype(np.float64)
        v0 = val_mrr(Sv)
        if v0 > best0[0]:
            best0 = (v0, (W.copy(), b.copy()), ep)
        for w in WGRID:
            vw = v0 if w == 0 else val_mrr(Sv + w * logprior[None, :])
            if vw > bestp[0]:
                bestp = (vw, (W.copy(), b.copy()), ep, w)
    Wn, bn = best0[1]
    Wp, bp, ep_p, w_p = bestp[1][0], bestp[1][1], bestp[2], bestp[3]
    S0 = (Ftc @ Wn + bn).astype(np.float64)
    Sp = (Ftc @ Wp + bp).astype(np.float64) + w_p * logprior[None, :]
    return {"no prior": S0, "tuned prior": Sp}, {"no prior": (best0[2], 0.0, best0[0]), "tuned prior": (ep_p, w_p, bestp[0])}


# ------------------------------------------------------------ run
MODELS = {}  # name -> {subset: {metric: per-peptide mean over seeds}} and per-seed mrr
t0 = time.time()
for variant in a.variants:
    per = {"no prior": [], "tuned prior": []}
    for sd in a.seeds:
        S, ch = train(variant, sd)
        for lab in per:
            per[lab].append({sub: per_peptide(S[lab][SUBSETS[sub]], [KN[sub][i] for i in SUBSETS[sub]]) for sub in SUBSETS})
        print(f"{variant} seed {sd}: no prior epoch {ch['no prior'][0]} (validation MRR {ch['no prior'][2]:.4f}); "
              f"tuned prior epoch {ch['tuned prior'][0]}, w {ch['tuned prior'][1]:g} (validation {ch['tuned prior'][2]:.4f})  [{time.time() - t0:.0f} s]", flush=True)
    for lab in per:
        MODELS[f"linear, {variant}, {lab}"] = {
            sub: {"mean": {k: np.mean([r[sub][k] for r in per[lab]], axis=0) for k in per[lab][0][sub]},
                  "seeds": [r[sub]["mrr"] for r in per[lab]]} for sub in SUBSETS}

# ------------------------------------------------------------ report
rng = np.random.default_rng(a.seed)
print("\n" + "=" * 118)
print("T-CELL RESULTS (plain mean over peptides; 95% interval resamples peptides, probably too narrow; mean of seeds per peptide)")
for sub in SUBSETS:
    n = len(SUBSETS[sub])
    idx = rng.integers(0, n, size=(a.boot, n)).astype(np.int32)

    def ci(v, signed=False):
        m = float(v.mean())
        bs = v[idx].mean(1)
        lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
        return f"{m:+.3f} ({lo:+.3f} to {hi:+.3f})" if signed else f"{m:.3f} ({lo:.3f}-{hi:.3f})"

    base = AR[sub]["model"]["mrr"]
    print(f"\n--- subset {sub}: {n} peptides, multi-allele share {np.mean([len(KN[sub][i]) >= 2 for i in SUBSETS[sub]]):.3f}")
    print(f"  {'model':52s}{'MRR':>26s}{'top-1':>8s}{'top-5':>8s}{'top-10':>8s}{'AlleleRank minus model':>34s}   per-seed MRR")
    print(f"  {'AlleleRank (mean of seeds)':52s}{ci(base):>26s}{AR[sub]['model']['top1'].mean():8.3f}{AR[sub]['model']['top5'].mean():8.3f}"
          f"{AR[sub]['model']['top10'].mean():8.3f}{'':>34s}   " + ", ".join(f"{x.mean():.3f}" for x in AR[sub]["seeds"]))
    print(f"  {'count prior (from score_tcell.py)':52s}{ci(AR[sub]['prior']['mrr']):>26s}{AR[sub]['prior']['top1'].mean():8.3f}"
          f"{AR[sub]['prior']['top5'].mean():8.3f}{AR[sub]['prior']['top10'].mean():8.3f}{ci(base - AR[sub]['prior']['mrr'], True):>34s}")
    for name, v in MODELS.items():
        m = v[sub]["mean"]
        print(f"  {name:52s}{ci(m['mrr']):>26s}{m['top1'].mean():8.3f}{m['top5'].mean():8.3f}{m['top10'].mean():8.3f}"
              f"{ci(base - m['mrr'], True):>34s}   " + ", ".join(f"{x.mean():.3f}" for x in v[sub]["seeds"]))
print("\nNotes: post hoc; the linear models are my own baselines trained on MUNIS training positives only; epoch and prior weight chosen on MUNIS")
print("validation peptides; the T-cell peptides were scored once per model and seed and not used for any choice. Intervals omit the seed spread.")
