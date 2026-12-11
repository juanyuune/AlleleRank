#!/usr/bin/env bash
# Full-data models, three seeds: AlleleRank (ranking loss, no flank encoder) and the pair-wise loss.
# Arguments as in the authors' chain_full2.sh / chain_noflank.sh / chain_final3.sh. The test split is not scored here
# (--eval_test 0); test scoring is done once per frozen model with scripts/rank_test_all.py.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p results/final
COMMON="--mode independent --outdir results/final --windows 8 6 2 4 --filters 256 --hidden 500 --esm esm2_t6_8M_UR50D --epochs 1 --patience 1 --max_train 0 --max_eval 0 --rank_n 2000 --eval_test 0"
for s in 0 1 2; do
  $PY scripts/train_mcnn.py $COMMON --loss bce  --seed $s --tag full_pair_s$s > results/final/full_pair_s$s.log 2>&1
  $PY scripts/train_mcnn.py $COMMON --loss rank --use_flanks 0 --seed $s --tag full_noflank_rank_s$s > results/final/full_noflank_rank_s$s.log 2>&1
done
