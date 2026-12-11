"""Tie diagnostic for the ARDisplay-I comparison (CPU only; reads saved scores).
Runs scripts/ard_score_compare.py with its output suppressed, then prints the weighted MRR of each AlleleRank seed under
four tie rules: stored order (argsort), expected rank under random tie-breaking, optimistic and pessimistic
(rules: docs/ard_comparison_rules.md). Done for the fixed 3,000-peptide sample and for the full test set, with the number
of peptides whose best known allele is tied and how many of those sit at the logit clip bound (|score| > 16).
"""
import io, contextlib, numpy as np
buf = io.StringIO(); g = {"__name__": "cmp"}
with contextlib.redirect_stdout(buf):
    exec(compile(open("scripts/ard_score_compare.py").read(), "ard_score_compare", "exec"), g)
Z, ar, wt, idx, known, W = g["Z"], g["ar"], g["wt"], g["idx"], g["known"], g["W"]
rr_rules, ka, peps_all, TAGS = g["rr_rules"], g["ka"], g["peps_all"], g["TAGS"]
print("SAMPLE (3,000): weighted MRR  stored (argsort ties) / expected / optimistic / pessimistic")
for t, z, r in zip(TAGS, Z, ar):
    S = z["S"][idx].astype(np.float64)
    topv = np.array([S[i][known[i]].max() for i in range(len(known))])
    tied = r[:, 3] > 1
    print(f"  {t}: {(wt*z['mrr'][idx]).sum():.4f} / {(wt*r[:,0]).sum():.4f} / {(wt*r[:,1]).sum():.4f} / {(wt*r[:,2]).sum():.4f}"
          f" | tied at best known score: {int(tied.sum())}, of which at clip bound: {int((tied & (np.abs(topv) > 16)).sum())}")
nk = Z[0]["n_known"]; multi = nk >= 2
wf = np.where(multi, W / multi.sum(), (1 - W) / (~multi).sum())
kf = [ka[p] for p in peps_all]
print("FULL TEST (%d): same four values | share of all scores at clip bound" % len(kf))
for t, z in zip(TAGS, Z):
    S = z["S"].astype(np.float64)
    r = np.array([rr_rules(S[i], kf[i]) for i in range(len(kf))])
    print(f"  {t}: {(wf*z['mrr']).sum():.4f} / {(wf*r[:,0]).sum():.4f} / {(wf*r[:,1]).sum():.4f} / {(wf*r[:,2]).sum():.4f}"
          f" | clip share {np.mean(np.abs(z['S']) > 16.0):.4f}")
