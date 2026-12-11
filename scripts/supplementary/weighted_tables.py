#!/usr/bin/env python3
"""Weighted (rule i) grid values for Supplementary Tables S1 and S2 (earlier numbering: Tables 11 and 12 = S1, Table 7 = S2) from the saved per-peptide files.

Weights: 0.172 for peptides with >= 2 known alleles, 0.828 for the others (true multi-allele share, rule i).
Groups are defined by the stored n_known of each file (as in the text). Intervals: 2,000 bootstrap resamples
within the two groups, seed 0; paired differences are computed per peptide before resampling.
S1 (old Tables 11/12): mean of seeds 0-2 per peptide (as in the legend). S2 (old Table 7): five folds pooled (10,000 peptides).
Each row prints the UNWEIGHTED MRR too, to compare with the numbers currently in the grid, and the value the text
already gives, to check the reconstruction.

  $P -I scripts/supplementary/weighted_tables.py            (run from the project root)
"""
import numpy as np

M = ["mrr", "top1", "top5"]
W1, W0, B = 0.172, 0.828, 2000


def load(files, suffix, tag=""):
    """peptide keys (first file's order), n_known, {metric: mean over files}."""
    keys, nk, acc = None, None, {m: [] for m in M}
    for f in files:
        z = np.load(f, allow_pickle=True)
        pep = [tag + str(p) for p in z["pep"]]
        assert len(set(pep)) == len(pep), f"repeated peptides in {f}"
        pos = {p: i for i, p in enumerate(pep)}
        if keys is None:
            keys, nk = pep, np.asarray(z["n_known"])
        else:
            assert set(pep) == set(keys), f"peptide sets differ: {f}"
        order = [pos[p] for p in keys]
        assert np.array_equal(np.asarray(z["n_known"])[order], nk), f"n_known differs: {f}"
        for m in M:
            acc[m].append(np.asarray(z[m + suffix], float)[order])
    return keys, nk, {m: np.mean(acc[m], 0) for m in M}


def concat(parts):
    keys = sum([p[0] for p in parts], [])
    return keys, np.concatenate([p[1] for p in parts]), {m: np.concatenate([p[2][m] for p in parts]) for m in M}


def summarize(x, multi):
    xm, xs = x[multi], x[~multi]
    pt = W1 * xm.mean() + W0 * xs.mean()
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(B // 200):
        im = rng.integers(0, len(xm), (200, len(xm)))
        is_ = rng.integers(0, len(xs), (200, len(xs)))
        bs.append(W1 * xm[im].mean(1) + W0 * xs[is_].mean(1))
    bs = np.concatenate(bs)
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def fmt(t, diff):
    pt, lo, hi = t
    if diff:
        return f"{pt:+.3f} ({lo:+.3f} to {hi:+.3f})"
    return f"{pt:.3f} ({lo:.3f}-{hi:.3f})"


def show(name, A, multi, B_=None, expect=""):
    diff = B_ is not None
    cols = []
    for m in M:
        x = A[m] - B_[m] if diff else A[m]
        cols.append(fmt(summarize(x, multi), diff))
    unw = (A["mrr"] - B_["mrr"]).mean() if diff else A["mrr"].mean()
    print(f"{name:<58} MRR {cols[0]:<28} top-1 {cols[1]:<28} top-5 {cols[2]:<28} | unweighted MRR {unw:+.4f}   {expect}")


def table11_12():
    R = "results/final_list0/rescore_pp/"
    seeds = [0, 1, 2]
    g = lambda stem, suf: load([f"{R}{stem}_s{s}_n2000.npz" for s in seeds], suf)
    NF = g("full_noflank_rank", "")
    F = g("full_rank", "")
    FP = g("full_rank", "_prior")
    P = g("full_pair", "")
    PP = g("full_pair", "_prior")
    for o in (F, FP, P, PP):
        assert o[0] == NF[0] or set(o[0]) == set(NF[0])
    # align everything to NF order
    def al(o):
        pos = {p: i for i, p in enumerate(o[0])}
        ix = [pos[p] for p in NF[0]]
        return {m: o[2][m][ix] for m in M}
    NFa, Fa, FPa, Pa, PPa = NF[2], al(F), al(FP), al(P), al(PP)
    multi = NF[1] > 1
    print(f"\n=== Tables 11 and 12: {len(NF[0])} peptides, {multi.sum()} multi-allele ({multi.mean():.3f}) ===")
    print("--- Table 11 rows (current unweighted grid: 0.715, 0.712, 0.700, 0.683, 0.522)")
    show("Ranking loss, no flank encoder (selected)", NFa, multi, expect="text: 0.719 (0.704-0.733)")
    show("Ranking loss, with flank encoder", Fa, multi, expect="text: 0.717 (0.702-0.730)")
    show("Ranking loss, with flank encoder, plus prior", FPa, multi)
    show("Pair-wise loss plus frequency prior", PPa, multi, expect="text: 0.687 (0.673-0.702)")
    show("Pair-wise loss alone", Pa, multi, expect="text: 0.527 (0.513-0.541)")
    print("--- Table 12 rows (A minus B)")
    show("Ranking loss with flanks minus pair-wise plus prior", Fa, multi, PPa, "text: +0.030 (+0.021 to +0.039)")
    show("Ranking loss with flanks minus pair-wise alone", Fa, multi, Pa, "text: +0.190 (+0.177 to +0.203)")
    show("Ranking loss with flanks plus prior minus without prior", FPa, multi, Fa)
    show("Ranking loss with flanks minus without flanks", Fa, multi, NFa, "text (no flank minus flank): +0.002 (-0.005 to +0.008)")
    show("(legend) no flank minus pair-wise plus prior", NFa, multi, PPa, "text: +0.032 (+0.022 to +0.041)")
    show("(legend) no flank minus pair-wise alone", NFa, multi, Pa, "text: +0.192 (+0.178 to +0.205)")


def table7():
    R = "results/cmp/rescore_pp/"
    parts = {k: [] for k in ("P", "PP", "R", "RP")}
    for f in range(5):
        tag = f"f{f}|"
        parts["P"].append(load([f"{R}s4_h500_f{f}_n2000.npz"], "", tag))
        parts["PP"].append(load([f"{R}s4_h500_f{f}_n2000.npz"], "_prior", tag))
        parts["R"].append(load([f"{R}l_rank_f{f}_n2000.npz"], "", tag))
        parts["RP"].append(load([f"{R}l_rank_f{f}_n2000.npz"], "_prior", tag))
    S = {k: concat(v) for k, v in parts.items()}
    base = S["P"]
    for k in S:
        assert S[k][0] == base[0] and np.array_equal(S[k][1], base[1]), f"{k} misaligned with pair-wise"
    multi = base[1] > 1
    print(f"\n=== Table 7: {len(base[0])} peptides, {multi.sum()} multi-allele by stored count ({multi.mean():.3f}) ===")
    print("--- rows (current unweighted grid MRR: 0.355, 0.539, 0.571, 0.556)")
    show("Pair-wise loss", S["P"][2], multi, expect="text: 0.361 (0.354-0.368)")
    show("Pair-wise loss + prior", S["PP"][2], multi, expect="text: 0.540 (0.531-0.549)")
    show("Ranking loss", S["R"][2], multi, expect="text: 0.575 (0.567-0.584)")
    show("Ranking loss + prior (as stored in the file)", S["RP"][2], multi)
    print("--- paired differences")
    show("ranking loss minus pair-wise loss", S["R"][2], multi, S["P"][2])
    show("both with prior (ranking+prior minus pair-wise+prior)", S["RP"][2], multi, S["PP"][2])
    show("ranking loss alone minus pair-wise + prior", S["R"][2], multi, S["PP"][2], "text: +0.035 (+0.028 to +0.043); top-1 +0.036; top-5 +0.041")


if __name__ == "__main__":
    table11_12()
    table7()