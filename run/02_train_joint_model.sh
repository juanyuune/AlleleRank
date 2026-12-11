#!/usr/bin/env bash
# Pair-wise joint model (MUNIS-style) used for Table 2: 500,000 training pairs, protein-grouped split.
# Commands as in the authors' batch1.sh (m500_prot) and batch2.sh (negative-sampling variants).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
$PY scripts/train_el.py --tag m500_prot --max_train 500000 --max_eval 100000 --epochs 1 --workers 4
# variants reported or used elsewhere (peptide-grouped split; negative ratio / pool) -- run only if needed:
# $PY scripts/train_el.py --tag m500_pep --split_mode peptide --max_train 500000 --max_eval 100000 --epochs 1 --workers 4
# C="--max_train 500000 --max_eval 100000 --epochs 1 --workers 4"
# $PY scripts/train_el.py --tag v_r1 --neg_ratio 1 $C
# $PY scripts/train_el.py --tag v_r3 --neg_ratio 3 $C
# $PY scripts/train_el.py --tag v_r3lm --neg_ratio 3 --length_match 1 $C
# $PY scripts/train_el.py --tag v_pp --neg_pool pos_proteins $C
# then: $PY scripts/rank_alleles.py --tag m500_prot   (see --help for the remaining arguments)
