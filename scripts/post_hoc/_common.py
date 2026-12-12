"""Shared helpers for the post-hoc analyses in scripts/post_hoc/ (CPU only; nothing is re-scored or re-trained).

Same definitions as scripts/mhcflurry_vs_allelerank.py and scripts/rank_test_all.py:
  * test peptides and allele order come from results/final/testall_<tag>.npz;
  * known alleles = positive HLA labels in the val + test splits of derived/el_train_dedup_split.csv;
  * weights: single- and multi-allele peptides are weighted to the TRUE multi-allele share of the 31,959 test peptides
    (rule i); intervals are 95% percentile intervals from a cluster bootstrap over source proteins;
  * ties between alleles are broken by allele order (stable sort); every value is a lower bound.
All analyses written with these helpers are POST HOC: they were added after the test split was scored. Report them as such.
"""
import os, sys
import numpy as np, pandas as pd


def metrics(S, known):
    order = np.argsort(-S, axis=1, kind="stable")
    rank_of = np.empty_like(order)
    rows = np.arange(S.shape[0])[:, None]
    rank_of[rows, order] = np.arange(S.shape[1])[None, :]
    best = np.array([rank_of[i, k].min() for i, k in enumerate(known)])
    return {"mrr": 1.0 / (best + 1), "hit1": (best < 1).astype(float), "hit5": (best < 5).astype(float),
            "hit10": (best < 10).astype(float)}


class Test:
    """Everything about the MUNIS test peptides that the post-hoc scripts need."""

    def __init__(self, tags, outdir="results/final", data="derived/el_train_dedup_split.csv", seed=0, boot=2000):
        self.boot, self.seed = boot, seed
        zs = [np.load(os.path.join(outdir, f"testall_{t}.npz"), allow_pickle=False) for t in tags]
        self.peps = [str(x) for x in zs[0]["peptides"]]
        self.alleles = [str(x) for x in zs[0]["alleles"]]
        for t, z in zip(tags[1:], zs[1:]):
            if [str(x) for x in z["peptides"]] != self.peps or [str(x) for x in z["alleles"]] != self.alleles:
                sys.exit(f"{t}: peptides or alleles differ from {tags[0]}")
        self.model = {k: np.mean([z[k] for z in zs], axis=0) for k in ["mrr", "hit1", "hit5", "hit10"]}
        self.model_seeds = [z["mrr"] for z in zs]
        d = pd.read_csv(data, keep_default_na=False, na_values=[""])
        d["is_hla"] = d.is_hla.astype(str).str.lower().isin(["true", "1"])
        d = d[d.is_hla]
        self.d = d
        aidx = {x: i for i, x in enumerate(self.alleles)}
        ks = d[(d.label == 1) & d.split.isin(["val", "test"])]
        ka = ks.groupby("pep").mhc.apply(lambda s: sorted(set(x for x in s)))
        self.known_names = [ka[p] for p in self.peps]
        self.known = [sorted(aidx[x] for x in k if x in aidx) for k in self.known_names]
        self.multi = np.array([len(k) >= 2 for k in self.known])
        self.n = len(self.peps)
        self.W = float(self.multi.mean())
        prior_n = d[(d.split == "train") & (d.label == 1)].mhc.value_counts().reindex(self.alleles).fillna(0).values
        self.prior = metrics(np.tile(np.log(prior_n + 1.0), (self.n, 1)), self.known)
        tp = d[(d.split == "test") & (d.label == 1)].groupby("pep").prot.agg(lambda s: s.value_counts().index[0])
        self.prot = pd.Series(self.peps).map(tp).values
        if pd.isna(self.prot).any():
            sys.exit("some test peptides have no source protein")
        self.rng = np.random.default_rng(seed)

    def weights(self, mask, share="true"):
        """Per-peptide weights inside `mask`. share='true': multi-allele share fixed at the test-set share (rule i);
        share='own': the share inside the subset (plain mean)."""
        w = np.zeros(self.n)
        m, s = mask & self.multi, mask & ~self.multi
        if share == "own" or m.sum() == 0 or s.sum() == 0:
            w[mask] = 1.0
            return w
        w[m] = self.W / m.sum()
        w[s] = (1 - self.W) / s.sum()
        return w

    def ci(self, x, mask=None, share="true", boot=None):
        """weighted mean and 95% cluster-bootstrap interval of per-peptide values x within mask."""
        mask = np.ones(self.n, bool) if mask is None else mask
        w = self.weights(mask, share)
        cid = pd.factorize(pd.Series(self.prot[mask]))[0]
        G = int(cid.max()) + 1
        xv, wv = x[mask], w[mask]
        sv = np.bincount(cid, weights=wv * xv, minlength=G)
        sw = np.bincount(cid, weights=wv, minlength=G)
        idx = self.rng.integers(0, G, size=(boot or self.boot, G))
        bs = sv[idx].sum(1) / sw[idx].sum(1)
        return float((wv * xv).sum() / wv.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    def fmt(self, x, mask=None, share="true", signed=False):
        m, lo, hi = self.ci(x, mask, share)
        return f"{m:+.3f} ({lo:+.3f} to {hi:+.3f})" if signed else f"{m:.3f} ({lo:.3f}-{hi:.3f})"


def norm_allele(x):
    import re
    return re.sub(r"[:*\s]", "", str(x)).upper()
