#!/usr/bin/env bash
# Score all 31,959 test peptides once with each frozen AlleleRank model, then summarise (about 5 million
# peptide-allele pairs per model). Needs results/rankscores_m500_prot.npz and results/rank_m500_prot.json (shipped)
# and the three models of run/03. Known alleles: positive HLA labels of the peptide in the validation and test splits.
# Run from the repository root with PY set to the python of the training environment (requirements/pytorch-env.txt).
set -euo pipefail
PY=${PY:-python}
TAGS="full_noflank_rank_s0 full_noflank_rank_s1 full_noflank_rank_s2"
# optional smoke test (do not report): $PY scripts/rank_test_all.py --outdir results/final --tags full_noflank_rank_s0 --limit 20
$PY scripts/rank_test_all.py --outdir results/final --tags $TAGS
$PY scripts/rank_test_all.py --outdir results/final --tags $TAGS --summary
# MHCflurry on the same test peptides; needs the separate environment envs/mhcf (requirements/mhcflurry-env.txt)
$PY scripts/score_test_mhcflurry.py > results/final/test_mhcflurry.txt 2>&1
