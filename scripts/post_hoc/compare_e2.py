"""Post hoc: test MRR of the 2-epoch AlleleRank run against the final 1-epoch models (CPU only).
  python scripts/post_hoc/compare_e2.py --new_dir $W/results/post_b --new_tag post_rank_e2_s0 \
     --final_dir $W/results/final --data $W/derived/el_train_dedup_split.csv"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import Test
ap = argparse.ArgumentParser()
ap.add_argument("--new_dir", required=True); ap.add_argument("--new_tag", required=True)
ap.add_argument("--final_dir", default="results/final"); ap.add_argument("--data", default="derived/el_train_dedup_split.csv")
ap.add_argument("--final_tags", nargs="+", default=["full_noflank_rank_s0", "full_noflank_rank_s1", "full_noflank_rank_s2"])
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
T = Test([a.new_tag], a.new_dir, a.data, 0, a.boot)
new = T.model
fin = []
for t in a.final_tags:
    z = np.load(os.path.join(a.final_dir, f"testall_{t}.npz"), allow_pickle=False)
    if [str(x) for x in z["peptides"]] != T.peps: sys.exit(f"{t}: peptides differ")
    fin.append({k: z[k] for k in ["mrr", "hit1", "hit5", "hit10"]})
print(f"{T.n} test peptides, true multi share {T.W:.3f}; post hoc; one new model (seed 0), one test scoring\n")
print(f"{'model':44s}{'weighted MRR':>24s}{'hit@1':>8s}{'hit@5':>8s}{'hit@10':>8s}")
def row(name, d):
    w = T.weights(np.ones(T.n, bool)); w = w / w.sum()
    print(f"{name:44s}{T.fmt(d['mrr']):>24s}" + "".join(f"{float((w*d[k]).sum()):8.3f}" for k in ['hit1', 'hit5', 'hit10']))
for t, d in zip(a.final_tags, fin): row(t + " (1 epoch)", d)
mean = {k: np.mean([d[k] for d in fin], axis=0) for k in fin[0]}
row("AlleleRank, mean of the 3 final seeds", mean)
row(a.new_tag + " (2 epochs)", new)
print("\npaired differences (new minus ...)")
print(f"  vs final seed 0 (same seed, 1 epoch): {T.fmt(new['mrr'] - fin[0]['mrr'], signed=True)}")
print(f"  vs mean of the 3 final seeds        : {T.fmt(new['mrr'] - mean['mrr'], signed=True)}")
print("\nreference (earlier post hoc runs): linear softmax over all alleles 0.753 (0.746-0.759); intervals omit seed variance")
