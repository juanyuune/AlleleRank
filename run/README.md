# Run scripts

Portable versions of the authors' original run scripts (`chain_final3.sh`, `chain_full2.sh`, `chain_noflank.sh`,
`batch1.sh`, `batch2.sh`, `queue_plm.sh`). Only these were changed: the hard-coded `cd` and interpreter paths became
`cd "$(dirname "$0")/.."` and `PY=${PY:-python}`, and the lines that waited for another job's process ID were removed.
Every training argument is as in the original.

Run from anywhere: `PY=/path/to/training/python bash run/03_train_final_models.sh`.
The `l_rank`, `nomcnn_rank`, `r8_rank_esmrand` and `e35_rank` runs of Supplementary Table S4 and the five-fold `s4_h500` baseline are in
`06_five_fold_comparisons.sh`; their arguments were rebuilt from the `run_<tag>.json` files saved with each run (see the header of that script).

- `06_five_fold_comparisons.sh`: five-fold baseline, ranking-loss and ablation runs (Supplementary Tables S2 and S4; the no-MCNN runs give the plain-head row of S4 on folds 0 and 1 and the five-fold comparison of scripts/supplementary/plain5.py).
- `07_test_scoring.sh`: test scoring of the frozen models and the MHCflurry baseline.
