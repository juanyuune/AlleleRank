#!/usr/bin/env bash
# Cross-validation comparisons: the pair-wise baseline s4_h500, the ranking loss (l_rank) and the no-MCNN ablation
# on all five folds, and the random-ESM-2 and ESM-2 35M ablations on folds 0 and 1 (as in the saved results).
# Arguments are those saved in each run's run_<tag>.json (fold 0); seed 0. 19 training runs. Recorded time for fold 0 on
# the authors' GPU: about 20 (s4_h500), 40 (l_rank), 42 (no MCNN), 44 (random ESM-2) and 121 (ESM-2 35M) minutes,
# so roughly 14 hours in all.
# Run from the repository root with PY set to the python of the training environment (requirements/pytorch-env.txt).
set -euo pipefail
PY=${PY:-python}
unset FREEZE_LM RANK_ACCUM   # these environment variables change the defaults of train_mcnn.py
COMMON="--data derived/el_train_dedup_split.csv --seqs munis_code/seqs.py --esm esm2_t6_8M_UR50D --use_flanks 1 --mcnn 1 --windows 8 6 2 4 --filters 256 --hidden 500 --dropout 0.7 --region pep --max_train 500000 --max_eval 100000 --epochs 1 --patience 1 --batch_size 64 --lr 0.001 --lr_lm 0.0001 --workers 4 --amp 0 --seed 0 --eval_test 0 --select auc --mode cross --n_folds 5 --rank_k 16 --rank_batch 8 --rank_temp 1.0 --rank_lambda 1.0 --prior_w 0.5"
for f in 0 1 2 3 4; do
  # pair-wise (binary cross-entropy) baseline: configuration s4_h500 of the architecture search
  $PY scripts/train_mcnn.py $COMMON --loss bce --rank_n 500 --outdir results/search --tag s4_h500_f$f --fold $f
  # ranking loss
  $PY scripts/train_mcnn.py $COMMON --loss rank --rank_n 2000 --outdir results/loss --tag l_rank_f$f --fold $f
  # ablation without the convolutions
  $PY scripts/train_mcnn.py $COMMON --loss rank --rank_n 2000 --outdir results/plm --tag nomcnn_rank_f$f --fold $f --mcnn 0 --head_dropout 1 --windows 4 6
done
for f in 0 1; do
  # ablations of the language model: random weights, and ESM-2 35M
  $PY scripts/train_mcnn.py $COMMON --loss rank --rank_n 2000 --outdir results/plm --tag r8_rank_esmrand_f$f --fold $f --esm_random 1
  $PY scripts/train_mcnn.py $COMMON --loss rank --rank_n 2000 --outdir results/plm --tag e35_rank_f$f --fold $f --esm esm2_t12_35M_UR50D --rank_accum 4
done
# Re-score every run with the 2,000-peptide ranking check; known alleles are taken from the whole table.
# Output: <outdir>/rescore_pp_whole/<tag>_n2000.npz and <outdir>/rescore_rank_whole.csv
# The authors scored s4_h500 in a folder results/cmp that linked to the results/search models; here it is scored in
# results/search, so scripts/supplementary/prior5.py needs --P results/search/rescore_pp_whole/s4_h500_f{f}_n2000.npz
$PY -I scripts/rank_eval_whole.py --outdir results/search --rank_n 2000 --tags s4_h500_f0 s4_h500_f1 s4_h500_f2 s4_h500_f3 s4_h500_f4
$PY -I scripts/rank_eval_whole.py --outdir results/loss --rank_n 2000 --tags l_rank_f0 l_rank_f1 l_rank_f2 l_rank_f3 l_rank_f4
$PY -I scripts/rank_eval_whole.py --outdir results/plm --rank_n 2000 --tags nomcnn_rank_f0 nomcnn_rank_f1 nomcnn_rank_f2 nomcnn_rank_f3 nomcnn_rank_f4 r8_rank_esmrand_f0 r8_rank_esmrand_f1 e35_rank_f0 e35_rank_f1
