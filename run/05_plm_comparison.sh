#!/usr/bin/env bash
# Frozen-language-model comparison (folds 0 and 1 of 5). Arguments as in the authors' queue_plm.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p results/plm
for spec in "fz8_rank esm2_t6_8M_UR50D" "fz35_rank esm2_t12_35M_UR50D" "fzank_rank ankh_base"; do
  set -- $spec
  for f in 0 1; do
    FREEZE_LM=1 $PY scripts/train_mcnn.py --mode cross --n_folds 5 --fold $f --tag $1_f$f --outdir results/plm --windows 8 6 2 4 --filters 256 --hidden 500 --loss rank --rank_k 16 --rank_batch 8 --epochs 1 --max_train 500000 --max_eval 100000 --rank_n 2000 --seed 0 --eval_test 0 --esm $2
  done
done
