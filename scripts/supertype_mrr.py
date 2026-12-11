#!/usr/bin/env python3
"""Supertype-level MRR, manuscript definition (paragraph 'Supertype-level MRR').

Correct set of a peptide = its known alleles + every panel allele whose supertype equals the
supertype of at least one known allele. MRR = 1 / best rank (156-allele ranking) over the correct set.
Alleles without an assignment (HLA-C for Sidney, composite/unclassified/absent) are correct only if
known. Peptides whose known alleles are all unassigned are left out and counted.
Methods: model (per seed), train-frequency prior (alleles ranked by training positives), random.
Also prints the strict MRR on the same peptides (the supertype value cannot be lower).

  $P -I scripts/supertype_mrr.py derived/panel_supertypes.csv derived/el_train_dedup_split.csv NPZ [NPZ ...]
"""
import sys
import numpy as np
import pandas as pd

W1, W0, NB = 0.172, 0.828, 2000   # rule (i): true multi-allele share


def wstat(x, multi):
    xm, xs = x[multi], x[~multi]
    pt = W1 * xm.mean() + W0 * xs.mean()
    rng = np.random.default_rng(0)
    bs = np.concatenate([W1 * xm[rng.integers(0, len(xm), (200, len(xm)))].mean(1) + W0 * xs[rng.integers(0, len(xs), (200, len(xs)))].mean(1) for _ in range(NB // 200)])
    return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main(map_csv, split_csv, *npzs):
    R = pd.read_csv(map_csv).set_index('allele')
    d = pd.read_csv(split_csv, keep_default_na=False, na_values=[''], usecols=['mhc', 'pep', 'label', 'split'])
    kn = d[(d.label == 1) & d.split.isin(['val', 'test'])].groupby('pep').mhc.agg(set).to_dict()
    tr = d[(d.label == 1) & (d.split == 'train')].mhc.value_counts().to_dict()
    rng = np.random.default_rng(0)
    Z0 = np.load(npzs[0], allow_pickle=True)
    alleles = [str(a) for a in Z0['alleles']]
    pos = {a: i for i, a in enumerate(alleles)}
    A = len(alleles)
    schemes = {
        'sidney2008': R.sidney.where(lambda s: s.notna() & (s != 'Unclassified') & ~s.astype(str).str.contains(' ')),
        'structure2023': R.group2023,
    }
    prior_rank = np.empty(A, int)
    prior_rank[np.argsort(-np.array([tr.get(a, 0) for a in alleles]), kind='stable')] = np.arange(1, A + 1)
    for name, m in schemes.items():
        lab = [m.get(a) if isinstance(m.get(a), str) else None for a in alleles]
        members = {}
        for i, g in enumerate(lab):
            if g: members.setdefault(g, []).append(i)
        print(f'\n=== {name}: {sum(x is not None for x in lab)}/{A} alleles labelled, {len(members)} groups')
        for si, f in enumerate(npzs):
            Z = np.load(f, allow_pickle=True)
            assert [str(a) for a in Z['alleles']] == alleles
            S, peps = Z['S'], [str(p) for p in Z['peptides']]
            order = np.argsort(-S, 1, kind="stable")
            rank = np.empty_like(order)
            rank[np.arange(len(S))[:, None], order] = np.arange(1, A + 1)[None, :]
            out = {k: [] for k in ('strict', 'model', 'prior', 'random')}
            nlab, left, mflag = [], 0, []
            for i, p in enumerate(peps):
                ks = [pos[a] for a in kn.get(p, ()) if a in pos]
                gs = {lab[j] for j in ks} - {None}
                if not gs:
                    left += 1
                    continue
                ok = set(ks)
                for g in gs: ok.update(members[g])
                ok = sorted(ok)
                rr = rng.permutation(A) + 1
                out['strict'].append(1.0 / rank[i, ks].min())
                out['model'].append(1.0 / rank[i, ok].min())
                out['prior'].append(1.0 / prior_rank[ok].min())
                out['random'].append(1.0 / rr[ok].min())
                nlab.append(len(gs)); mflag.append(len(ks) > 1)
            v = {k: np.array(x) for k, x in out.items()}
            mf = np.array(mflag)
            print(f'seed file {si}: scored {len(v["model"])} ({int(mf.sum())} with >=2 known alleles), left out {left}')
            for k in ('strict', 'model', 'prior', 'random'):
                pt, lo, hi = wstat(v[k], mf)
                print(f'    {k:<7} unweighted {v[k].mean():.4f} | weighted (rule i) {pt:.4f} ({lo:.4f}-{hi:.4f})')
            d = wstat(v['model'] - v['prior'], mf)
            print(f'    paired model minus prior, weighted: {d[0]:+.4f} ({d[1]:+.4f} to {d[2]:+.4f})')


if __name__ == '__main__':
    main(*sys.argv[1:])
